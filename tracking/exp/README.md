# Local tracking methods

The [tracking engine](../tracker/engine.py) selects inference features through the [runtime and tracker configuration](../../configs/base.toml). The [training loop](../training/trainer.py) uses the distillation code to produce a standalone Tiny checkpoint. The [benchmark](../evaluation/ablation.py) measures combinations of these methods.

## Inference

| Package | Files | Control |
| --- | --- | --- |
| [Acceleration](acceleration/) | [precision.py](acceleration/precision.py), [template_cache.py](acceleration/template_cache.py), [cuda_graph.py](acceleration/cuda_graph.py), [async_io.py](acceleration/async_io.py) | `--precision`, `--no-z-cache`, `--no-cuda-graph`, `--no-async-io` |
| [Motion](motion/) | [kalman.py](motion/kalman.py), [adaptive_skip.py](motion/adaptive_skip.py) | `--set tracker.adaptive_skip.enabled=true` or `--no-skip` |
| [Occlusion](occlusion/) | [delta_t_sensor.py](occlusion/delta_t_sensor.py), [guard.py](occlusion/guard.py), [progressive_search.py](occlusion/progressive_search.py), [recovery.py](occlusion/recovery.py) | `--no-sensor`, `--no-guard` |

CUDA Graph replay uses cached template tokens. Disable both options to measure uncached inference. The guard uses motion prediction to decide when to skip inference and how to move the search region when the target is hidden. The [backbone](../models/vim_backbone.py) exposes time-step statistics, and the monitor interprets them.

Use [motion](../../examples/03_kalman_filter.py) and [occlusion](../../examples/04_occlusion_guard.py) with a separate detector using the base installation.

```python
from trackingmamba.exp.motion import ConstantVelocityKalman
from trackingmamba.exp.occlusion import OcclusionGuard
```

## Training

[distiller.py](distillation/distiller.py) builds the teacher, student and training-only feature projection. [losses.py](distillation/losses.py) combines supervised and distillation losses. The [training configuration](../../configs/finetune_s2t.toml) sets the weights for each loss.

## Import changes

| Previous module | Current module |
| --- | --- |
| `trackingmamba.inference.cuda_graph`, `trackingmamba.inference.template_cache` | `trackingmamba.exp.acceleration.cuda_graph`, `trackingmamba.exp.acceleration.template_cache` |
| `trackingmamba.utils.async_io` | `trackingmamba.exp.acceleration.async_io` |
| Precision selection in `trackingmamba.inference.runtime` | `trackingmamba.exp.acceleration.precision` |
| `trackingmamba.motion.*` | `trackingmamba.exp.motion.*` |
| `trackingmamba.occlusion.*` | `trackingmamba.exp.occlusion.*` |
| `trackingmamba.training.distiller`, `trackingmamba.training.losses` | `trackingmamba.exp.distillation.distiller`, `trackingmamba.exp.distillation.losses` |

The top-level `Tracker` API, the public motion and occlusion exports, the TOML files and the Bash commands retain their existing interfaces.
