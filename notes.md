The previous profiler covered only part of an iteration. It missed LOD selection, rasterization, backward propagation, optimizer updates, and several training operations.

I've updated the profiling pipeline to measure the **entire training iteration**, while preserving the existing detailed metrics.

## 1. Profiling stages

| Stage | Measured operations |
|---|---|
| `octree_ms` | LOD selection and voxel prefiltering |
| `mlp_ms` | Feature gathering, MLP decoding, masking, packing and attribute generation |
| `rasterizer_ms` | Projection, sorting, blending and visibility calculation |
| `backward_ms` | Complete backward propagation |
| `loss_ms` | Ground-truth transfer, L1, SSIM and regularization |
| `training_statis_ms` | Training statistics and gradient writeback |
| `densification_ms` | Anchor growing and pruning |
| `optimizer_ms` | Adam updates and gradient clearing |
| `other_ms` | Remaining time between measured stages |

Setup, validation, model saving and checkpoint operations are also instrumented separately.

Two additional measurements track the overall cost.

- `wall_ms` — synchronized end-to-end elapsed time.
- `cuda_span_ms` — complete CUDA event timeline.

Nested measurements are excluded from stage summation to prevent double counting.

## 2. Experimental validation

I ran 40 training iterations on a Bonsai subset using the RTX 3090, including densification, validation and model saving.

For 29 ordinary iterations after warmup:

| Stage | Mean time | Share |
|---|---:|---:|
| Octree | 1.053 ms | 5.67% |
| MLP | 2.231 ms | 12.02% |
| Rasterizer | 2.447 ms | 13.18% |
| Backward | 9.133 ms | 49.20% |
| Loss | 0.692 ms | 3.73% |
| Training statistics | 1.108 ms* | 5.14% |
| Optimizer | 1.436 ms | 7.74% |
| Remaining operations | — | 3.32% |
| **Total wall time** | **18.596 ms** | |

*Statistics ran on 25 of these 29 iterations.*

The four proposed stages account for **80.07%** of ordinary iteration time on the CUDA timeline. Densification iterations averaged **60.04 ms**, demonstrating why they should be analyzed separately.

These results validate the instrumentation on a reduced-resolution, short training run. They are preliminary performance measurements.

## 3. Usage

Enable profiling in [config.py](config.py).

```python
PROFILING = True
```

Run training normally, then generate the stage summary.

```bash
python -m utils.profile_summary \
    <model_path>/profiling.jsonl \
    --phase train \
    --warmup 5
```

The report includes mean, P50, P95, stage percentages, and separate breakdowns for ordinary and special iterations.

- [Profiling implementation](utils/profiling.py)
- [Summary tool](utils/profile_summary.py)
- [Experimental profiling log](/tmp/octree-stages.ukcRIF7f/bonsai-profiling.jsonl)
- [Experimental summary](/tmp/octree-stages.ukcRIF7f/training-summary.txt)

All four regression tests passed, and all 81 experimental records passed timing-accounting checks.

Profiling remains disabled by default. Changes have not been committed.