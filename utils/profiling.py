"""CUDA stage timings and synchronized wall time for each iteration or rendered view."""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import torch

import config


# Only these non-overlapping intervals contribute to the total. All other
# timers (for example pack_index inside pack inside mlp) are diagnostic.
STAGES = (
    "setup", "octree", "mlp", "rasterizer", "loss", "backward", "progress", "report",
    "validation", "save", "training_statis", "densification", "stats_cleanup",
    "optimizer", "checkpoint",
)


def start_profile(model_path, phase, iteration, view=None, level=None):
    if not config.PROFILING:
        return None
    return FrameProfile(Path(model_path) / "profiling.jsonl", phase, iteration, view, level)


def stage(profile, name, *, peak_device=None):
    if profile is None:
        return nullcontext()
    return profile.measure(name, peak_device)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


class FrameProfile:
    """Keep one frame independent of any validation views rendered before its backward stats."""

    def __init__(self, path, phase, iteration, view, level):
        self.path = path
        self.row = dict(phase=phase, iteration=iteration, level=level)
        if view is not None:
            self.set_view(view)
        self.events = {}
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        # Drain work from setup or the previous view before starting the clock.
        torch.cuda.synchronize()
        self.wall_start = perf_counter()
        self.start.record()

    def set_view(self, view):
        self.row.update(view=view.image_name, width=view.image_width, height=view.image_height)

    @contextmanager
    def measure(self, name, peak_device):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if peak_device is not None:
            # PyTorch allocator peaks are device-wide, even for a single stage.
            baseline = torch.cuda.memory_allocated(peak_device)
            torch.cuda.reset_peak_memory_stats(peak_device)
        with torch.cuda.nvtx.range("octree." + name):
            start.record()
            yield
            end.record()
        self.events[name] = (start, end)
        if peak_device is not None:
            self.row[name + "_peak_allocated_delta_bytes"] = torch.cuda.max_memory_allocated(peak_device) - baseline

    def record_pack(self, n, k, mask, parent, repeated, dense, selected):
        self.mask = mask.detach().view(-1, k)
        # Logical payload per operation, counting one source read per output element.
        # Excludes internal indexing workspaces, caches and allocator padding.
        written = parent.nbytes + repeated.nbytes + dense.nbytes + selected.nbytes
        self.row.update(N=n, k=k, M=selected.shape[0], dtype=str(dense.dtype),
                        concatenated_all_bytes=dense.nbytes, repeated_bytes=repeated.nbytes,
                        masked_bytes=selected.nbytes, pack_logical_write_bytes=written,
                        pack_logical_read_bytes=written + mask.nbytes)

    def write(self, visibility_filter):
        # End the measured interval before the profiler's reductions and file I/O.
        self.end.record()
        torch.cuda.synchronize()
        row = self.row
        row["wall_ms"] = (perf_counter() - self.wall_start) * 1000
        row["cuda_span_ms"] = self.start.elapsed_time(self.end)
        for name, (start, end) in self.events.items():
            row[name + "_ms"] = start.elapsed_time(end)
        measured = sum(row.get(name + "_ms", 0.0) for name in STAGES)
        row["other_ms"] = row["cuda_span_ms"] - measured

        # Defer reductions and the single host transfer until after the measured work.
        a, k = self.mask.shape
        counts = self.mask.sum(dim=1)
        hist = counts.new_zeros(k + 1)
        hist.scatter_add_(0, counts, torch.ones_like(counts))
        values = torch.cat((hist, visibility_filter.sum().view(1))).tolist()
        del self.mask
        histogram, visible = values[:-1], values[-1]
        b = a - histogram[0]
        row.update(A=a, B=b, positive_radii=visible, active_offsets_hist=histogram,
                   inactive_anchors=histogram[0], inactive_anchor_ratio=_ratio(histogram[0], a),
                   A_over_N=_ratio(a, row["N"]), B_over_A=_ratio(b, a),
                   M_over_Ak=_ratio(row["M"], a * k))
        if "stats_write_ms" in row:
            row["stats_offsets_per_s"] = _ratio(visible * 1000, row["stats_write_ms"])
        with self.path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
