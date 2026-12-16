import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import config
from utils.profile_summary import summarize
from utils.profiling import STAGES, stage, start_profile


class SummaryTest(unittest.TestCase):
    def test_stage_shares_exclude_nested_timers(self):
        rows = [
            dict(wall_ms=11, cuda_span_ms=10, mlp_ms=6, pack_ms=4, other_ms=4),
            dict(wall_ms=31, cuda_span_ms=30, mlp_ms=4, pack_ms=2, densification_ms=20, other_ms=6),
        ]
        summary = {name: (count, mean, p50, p95, share)
                   for name, count, mean, p50, p95, share in summarize(rows)}
        self.assertNotIn("pack", summary)
        self.assertEqual(summary["densification"], (1, 20, 20, 20, 50))
        self.assertEqual(summary["mlp"][-1], 25)
        self.assertEqual(sum(item[-1] or 0 for item in summary.values()), 100)


@unittest.skipUnless(torch.cuda.is_available(), "requires the Octree-GS CUDA extensions")
class ProfilingTest(unittest.TestCase):
    def setUp(self):
        from scene import GaussianModel

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "profiling.jsonl"
        self.view = SimpleNamespace(image_name="test", image_height=32, image_width=32,
                                    FoVx=math.pi / 2, FoVy=math.pi / 2, camera_center=torch.zeros(3, device="cuda"),
                                    world_view_transform=torch.eye(4, device="cuda"),
                                    full_proj_transform=torch.eye(4, device="cuda"))
        torch.manual_seed(42)
        pc = self.pc = GaussianModel(n_offsets=3, appearance_dim=0, dist2level="progressive")
        pc._anchor = torch.tensor([[0., 0., 1.]] * 9, device="cuda")
        pc._anchor[2, 2] = -1  # First selected offset is behind the camera.
        pc._level = torch.zeros(9, 1, device="cuda")
        pc._offset = torch.zeros(9, 3, 3, device="cuda")
        pc._scaling = torch.full((9, 6), math.log(.15), device="cuda")
        pc._anchor_feat = torch.zeros(9, 32, device="cuda")
        pc._anchor_feat[:, :3] = 1
        pc._anchor_feat[2, :3] = torch.tensor([0., 1., -1.])
        pc._anchor_feat[8, 1] = -1
        pc.mlp_opacity = torch.nn.Linear(35, 3, bias=False, device="cuda")
        with torch.no_grad():
            pc.mlp_opacity.weight.copy_(torch.eye(3, 35, device="cuda") * .5)
        pc._prog_ratio = torch.ones(9, 1, device="cuda")
        pc._prog_ratio[5] = 0
        pc.transition_mask = torch.ones(9, dtype=torch.bool, device="cuda")
        self.visible = torch.zeros(9, dtype=torch.bool, device="cuda")
        self.visible[[2, 5, 8]] = True

    def test_training(self):
        from gaussian_renderer import render

        pc = self.pc
        results = []
        for enabled in (False, True):
            with patch.object(config, "PROFILING", enabled):
                profile = start_profile(self.log.parent, "train", 1, self.view)
            pkg = render(self.view, pc, SimpleNamespace(debug=False), torch.zeros(3, device="cuda"),
                         visible_mask=self.visible, retain_grad=True, profile=profile)
            screen = pkg["viewspace_points"]
            pc.mlp_opacity.zero_grad(set_to_none=True)
            with stage(profile, "loss"):
                loss = (pkg["render"] * torch.arange(32, device="cuda")).mean()
            with stage(profile, "backward"):
                loss.backward()
            pc.opacity_accum = torch.zeros(9, 1, device="cuda")
            pc.anchor_demon = torch.zeros_like(pc.opacity_accum)
            pc.offset_denom = torch.zeros(27, 1, device="cuda")
            pc.offset_gradient_accum = torch.zeros_like(pc.offset_denom)
            with torch.no_grad(), stage(profile, "training_statis"):
                pc.training_statis(screen, pkg["neural_opacity"], pkg["visibility_filter"],
                                   pkg["selection_mask"], self.visible, profile=profile)
            if profile:
                profile.write(pkg["visibility_filter"])
            self.assertEqual(self.log.exists(), enabled)
            results.append((pkg["render"], pc.opacity_accum, pc.anchor_demon, pc.offset_denom,
                            screen.grad, pc.offset_gradient_accum, pc.mlp_opacity.weight.grad))
        baseline, profiled = results
        torch.testing.assert_close(baseline[:4], profiled[:4], rtol=0, atol=0)
        # Pixel gradients accumulate via floating-point atomic adds in the rasterizer.
        torch.testing.assert_close(baseline[4:], profiled[4:], rtol=1e-5, atol=1e-6)
        self.assertEqual(pc.offset_denom.flatten().nonzero().flatten().tolist(), [24, 26])
        row = json.loads(self.log.read_text())
        self.assertEqual([row[key] for key in ("N", "A", "B", "M", "positive_radii")], [9, 3, 2, 3, 2])
        self.assertEqual(row["active_offsets_hist"], [1, 1, 1, 0])
        self.assertEqual(row["concatenated_all_bytes"], 9 * 22 * 4)
        self.assertEqual(row["stats_mask_bytes"], 3 * 9 * 3)
        self.assert_accounting(row)
        for key in ("mlp_ms", "rasterizer_ms", "loss_ms", "backward_ms",
                    "color_mlp_ms", "cov_mlp_ms", "pack_index_ms", "pack_ms",
                    "training_statis_ms", "stats_write_ms", "stats_offsets_per_s"):
            self.assertGreater(row[key], 0)

    def assert_accounting(self, row):
        self.assertGreater(row["wall_ms"], 0)
        self.assertGreater(row["cuda_span_ms"], 0)
        self.assertGreaterEqual(row["other_ms"], -1e-4)
        total = sum(row.get(name + "_ms", 0) for name in STAGES)
        self.assertAlmostEqual(total + row["other_ms"], row["cuda_span_ms"])
        self.assertGreaterEqual(row["mlp_ms"], row["pack_ms"] + row["opacity_mlp_ms"])

    @torch.no_grad()
    def test_timed_render(self):
        from gaussian_renderer import timed_render

        pc = self.pc
        pc.eval()
        pc.dist2level = "round"
        pc.levels, pc.standard_dist, pc.voxel_size = 1, 1., .1
        pc._extra_level = torch.zeros(9, device="cuda")
        pc._rotation = torch.tensor([[1., 0., 0., 0.]] * 9, device="cuda")
        self.view.resolution_scale = 1
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        args = self.view, pc, pipe, torch.zeros(3, device="cuda"), 4
        with patch.object(config, "PROFILING", False), patch.object(torch.cuda, "Event", side_effect=AssertionError):
            baseline, _ = timed_render(*args, profile=start_profile(self.log.parent, "render_test", 4, self.view))
        self.assertFalse(self.log.exists())
        with patch.object(config, "PROFILING", True):
            profile = start_profile(self.log.parent, "render_test", 4, self.view)
            result, elapsed = timed_render(*args, profile=profile)
        torch.testing.assert_close(result["render"], baseline["render"], rtol=0, atol=0)
        row = json.loads(self.log.read_text())
        self.assert_accounting(row)
        self.assertEqual(row["L"], 9)
        self.assertAlmostEqual(row["wall_ms"], elapsed * 1000)
        self.assertGreaterEqual(row["octree_ms"], row["lod_ms"] + row["prefilter_ms"])
        self.assertNotIn("backward_ms", row)

    @patch.object(config, "PROFILING", True)
    def test_empty_inactive_and_full(self):
        from gaussian_renderer import generate_neural_gaussians

        for a, active in [(0, False), (3, False), (3, True)]:
            self.pc._anchor_feat.fill_(1 if active else -1)
            self.pc._prog_ratio.fill_(1)
            profile = start_profile(self.log.parent, "render_test", 1, self.view)
            xyz, *_ = generate_neural_gaussians(self.view, self.pc, self.visible & bool(a), profile=profile)
            profile.write(torch.ones(len(xyz), device="cuda", dtype=torch.bool))
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([r["active_offsets_hist"] for r in rows], [[0]*4, [3, 0, 0, 0], [0, 0, 0, 3]])
        self.assertEqual([r["M_over_Ak"] for r in rows], [0, 0, 1])
        self.assertTrue(all("training_statis_ms" not in r for r in rows))
