# TrackingMamba-Edge

[Монгол](../README.md) · **English**

Real-time single-object tracking on a laptop GPU. Select a target in the first video frame and the tracker estimates its bounding box in each following frame.

This project adapts [TrackingMamba](https://github.com/KustTeamWQW/TrackingMamba) for limited GPU memory. On a GeForce MX450, the distilled **Vim-Tiny** tracker processed a full VIRAT clip without frame skipping at a three-run median of **49.5 FPS headless** and **46.0 FPS with HUD and video saving**. The **31.5 FPS live-display** result is from an earlier single run.

![End-to-end FPS on the MX450. Tiny and Small respectively reached 49.5 and 17.9 headless, 46.0 and 17.5 while saving, and 31.5 and 15.4 with live display. Tiny headless and save results are three-run medians; the other values are single runs.](figures/mx450-throughput.svg)

## Model lineage

This project builds on the original [TrackingMamba](https://github.com/KustTeamWQW/TrackingMamba) (2024). The report labels the original model **TrackingMamba v1** and the authors’ follow-up **TrackingMamba v2**. **TrackingMamba-Edge** is our adaptation of v1. Its Vim-Small teacher uses the original `TrackingMamba_ep0297.pth.tar` checkpoint.

The authors also released [TrackingMambaV2](https://github.com/KustTeamWQW/TrackingMambaV2) for mountain-jungle UAV tracking. Its implementation adds four-direction scanning, EinFFT and temporal enhancement. The experiments here cover the original tracker and Edge only. The `bimamba_type="v2"` setting in this code selects a bidirectional Vision Mamba block.

## What changed

- **Inference.** [The tracking engine](../tracking/tracker/engine.py) caches the initial template tokens, replays CUDA Graphs and works with asynchronous video I/O. On the MX450, these three optimizations took Tiny from 28.1 to 50.6 FPS before enabling the sensor and recovery logic.
- **Occlusion recovery.** [OcclusionGuard](../tracking/exp/occlusion/guard.py) combines confidence with changes in the Mamba time step. When the target disappears, a Kalman filter predicts its motion and the search region expands. Two consecutive detections confirm recovery.
- **Distillation.** [A frozen Vim-Small teacher](../tracking/exp/distillation/distiller.py) supervises the student's scores, boxes and features. The exported Vim-Tiny tracker has 7.93 million parameters. The feature projection layer is used only during training.

## Choose how to use TrackingMamba-Edge

The same package powers the Bash commands and the Python API. Use Python 3.12+ for the core library. The GPU tracking workflow was measured on Linux with Python 3.12, PyTorch 2.10 and CUDA 12.8.

| I want to… | From the checkout | Dependencies |
| --- | --- | --- |
| Use motion, occlusion recovery or metrics | `./install.sh base` | NumPy and the standard library |
| Track video or evaluate a checkpoint | `./install.sh tracking` | PyTorch, Vision Mamba dependencies and OpenCV |
| Prepare data and train the student | `./install.sh training` | Same GPU stack as tracking |
| Plot logs and benchmark results | `./install.sh analysis` | pandas, matplotlib, seaborn and OpenCV |
| Run every workflow | `./install.sh all` | Training and analysis |

The installer uses your active virtual environment or creates `.venv/` with Python 3.12, 3.13 or a newer system Python. On a fresh checkout run `PYTHON=python3.13 ./install.sh base` to select 3.13. GPU support depends on compatible PyTorch and Mamba builds. From the project root, run the profile you need, then activate the environment for Python commands. Bash launchers also recognize the local `.venv/`. Set `PYTHON` to select an interpreter explicitly.

### Command groups

Run the launchers from the repository root. [scripts/_common.sh](../scripts/_common.sh) locates the checkout, selects Python, adds the package to the import path and translates `tiny` or `small` into the matching TOML configuration. The launchers source it automatically.

- [Tracking](../scripts/tracking/) runs a video.
- [Training](../scripts/training/) prepares data and trains a student.
- [Evaluation](../scripts/evaluation/) scores sequences, benchmarks and plots results.

### Run a video

Install the GPU dependencies once with `./install.sh tracking`. The installer keeps an existing PyTorch installation and otherwise selects CUDA 12.8 wheels. For another CUDA build, install matching PyTorch and torchvision first. Building the Mamba extensions from source requires a compatible CUDA toolkit. For direct pip installation in a prepared environment use `python -m pip install --no-build-isolation '.[tracking]'`. The other available extras are `training`, `analysis` and `all`.

### Choose weights

The [trained Vim-Tiny checkpoint](../weights/checkpoints/vim-tiny_s2t_ep036_iou80p81_bs32.pth) is included. The two pretrained files below must be obtained separately for Small tracking or training.

| File relative to the project root | Purpose |
| --- | --- |
| `weights/pretrained/TrackingMamba_ep0297.pth.tar` | Vim-Small tracker and distillation teacher. Download it from the authors' [Baidu Netdisk share](https://pan.baidu.com/s/1nqiHEmr0yKuaMsQtEfqnNQ?pwd=3msn), enter access code `3msn`, extract it and save it at this path. |
| `weights/pretrained/vim_t_midclstok_ft_78p3acc.pth` | Tiny training initialization. Download the exact [Hugging Face checkpoint](https://huggingface.co/hustvl/Vim-tiny-midclstok/blob/main/vim_t_midclstok_ft_78p3acc.pth) and save it at this path. |
| `weights/checkpoints/vim-tiny_s2t_ep036_iou80p81_bs32.pth` | This project's selected Tiny tracker. Included for tracking. |

Start with the [Tiny configuration](../configs/vim_tiny.toml). Replace the video path with your own, draw a rectangle around the target and press Enter.

```bash
./scripts/tracking/track.sh tiny --video /path/to/video.mp4
```

With the [Tiny configuration](../configs/vim_tiny.toml), the following command runs the speed benchmark on the VIRAT clip used in the graph. The box is specific to this clip and uses pixel coordinates `x y width height`.

```bash
./scripts/tracking/track.sh tiny \
  --video ../datasets/video/VIRAT_S_010204_05_000856_000890.mp4 \
  --bbox 818 453 54 164 --no-display --no-hud --no-skip --warmup 20
```

Use `--save` to write video and boxes to `output/tracking_results/`. Use `--checkpoint /path/to/file.pth` to evaluate a different checkpoint for the same architecture.

### Embed the tracker in your own application

The API accepts RGB NumPy arrays with shape `(height, width, 3)` and dtype `uint8`. Convert OpenCV BGR frames with `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`. Use one tracker per video stream. Calling `initialize` again replaces the template and resets motion history.

The checkpoint argument accepts a local file path. Omit it to use the configured weights. A wheel includes the default TOML files. In a checkout the workspace defaults to the repository root. In a wheel installation it defaults to the current directory. Set `TRACKINGMAMBA_ROOT` before import to choose another workspace. The lookup for named files also supports `TRACKINGMAMBA_CHECKPOINT_DIR`.

### Where to make changes

The local additions live in [tracking/exp/](../tracking/exp/). The model and tracking loop are shared across all five benchmark presets.

| Added method | Implementation | Used by |
| --- | --- | --- |
| Precision selection, CUDA Graph replay, template cache and asynchronous video I/O | [exp/acceleration](../tracking/exp/acceleration/) | Tracking, video I/O and training precision selection |
| Kalman prediction and adaptive frame skipping | [exp/motion](../tracking/exp/motion/) | Occlusion guard and standalone NumPy applications |
| Mamba time-step monitoring, search expansion and recovery | [exp/occlusion](../tracking/exp/occlusion/) | Tracking engine and standalone NumPy applications |
| Vim-Small to Vim-Tiny distillation and losses | [exp/distillation](../tracking/exp/distillation/) | Training only |

| Shared code | Responsibility |
| --- | --- |
| [scripts](../scripts/) | Bash launchers. Use `--help` to list options. |
| [tracker](../tracking/tracker/) | Public API, frame results, tracking loop and video entry point |
| [models](../tracking/models/) | Vision Mamba backbone, prediction head, checkpoint loading and model outputs |
| [processing](../tracking/processing/) and [inference](../tracking/inference/) | Cropping, box decoding, device selection and PyTorch compatibility |
| [data](../tracking/data/) and [training](../tracking/training/) | Dataset preparation, sampling, training loop, validation and checkpoints |
| [evaluation](../tracking/evaluation/) | Sequence metrics, benchmarking and reports |
| [config](../tracking/config/) and [utils](../tracking/utils/) | TOML loading, overrides, display labels and logs |

For applications use `from trackingmamba import Tracker`. For direct imports of individual files use the [new module paths](../tracking/exp/README.md).

## Measurements

### Speed on a GeForce MX450

The chart above uses FP32 and the model-specific recovery settings. Each run tracked 583 frames and excluded the first 20 from timing statistics. Tiny headless and HUD+Save values are medians of three full-video runs. Small headless and live-display values are from one earlier run. Headless mode uses no display, overlays or video writer.

| Tracker | Parameters | Headless FPS | P95 frame time | Peak GPU allocation |
| --- | ---: | ---: | ---: | ---: |
| Vim-Small | 29.28 M | 17.9 | 56.4 ms | 384 MiB |
| Vim-Tiny | 7.93 M | 49.5 | 21.2 ms | 297 MiB |

### Accuracy on LaSOT Person

These one-pass evaluations used five sequences (`person-3`, `4`, `5`, `8`, `13`), 14,146 frames and eight occlusion events on a GeForce RTX 5060 with BF16. The results cover this subset only. Frame skipping was disabled.

| Tracker | Guard | Success AUC | Precision at 20 px | Mean IoU | Events recovered |
| --- | --- | ---: | ---: | ---: | ---: |
| Vim-Small | Off | 72.31% | 80.17% | 72.46% | 6/8 |
| Vim-Small | On | 70.67% | 77.36% | 70.81% | 7/8 |
| Vim-Tiny | Off | 60.82% | 70.46% | 60.83% | 3/8 |
| Vim-Tiny | On | 61.05% | 70.05% | 61.06% | 3/8 |

Small recovered one more target with the guard enabled, while its success AUC fell by 1.64 percentage points. Tiny gained 0.23 points in AUC with the same recovery count. These evaluations used shared thresholds before the per-model tuning for VIRAT.

## Prepare data, train and evaluate

The default dataset root is `../datasets`. Set `TRACKINGMAMBA_DATA_DIR` to use another location. The [dataset scanners](../tracking/data/scanners.py) expect this layout.

```text
../datasets/
├── raw/
│   ├── MOT17/<sequence>/{seqinfo.ini,gt/gt.txt,img1/}
│   ├── MOT20/<sequence>/{seqinfo.ini,gt/gt.txt,img1/}
│   ├── GOT-10k/train/<sequence>/
│   └── Person/person-<id>/{groundtruth.txt,img/,...}
└── video/
```

### Prepare source datasets and use them in the project

You do not need to copy source datasets to Hugging Face. Download each dataset yourself under its own access terms and license, extract it, and place it in the `raw/` layout above. The project scanners read the original annotations, so you do not need to create image crops or merge annotations first. A source with an unrecognized folder or annotation layout is skipped; check the `--dry-run` summary before writing manifests.

| Dataset | Expected layout and person selection |
| --- | --- |
| MOT17 / MOT20 | Put `seqinfo.ini`, `gt/gt.txt` and `img1/` under `raw/MOT17/<sequence>/` or `raw/MOT20/<sequence>/`. Frame images must use six-digit numbers and the extension specified by `seqinfo.ini`. The scanner keeps MOTChallenge rows with `conf == 1` and `class_id == 1` (pedestrian tracks). |
| GOT-10k | Put `meta_info.ini`, `groundtruth.txt` and eight-digit `.jpg` frames under `raw/GOT-10k/train/<sequence>/`. Only sequences whose `meta_info.ini` contains the `person` class are selected. Boxes in `groundtruth.txt` are `[x,y,w,h]`; `absence.label` and `cover.label` are used when present. |
| LaSOT Person | Put `groundtruth.txt`, eight-digit `.jpg` frames under `img/`, and, when available, `full_occlusion.txt` and `out_of_view.txt` under `raw/Person/person-<id>/`. Boxes in `groundtruth.txt` are `[x,y,w,h]`. This project uses LaSOT Person as a separate test source by default. |

Preprocessing reads the sources configured in `configs/prepare.toml`, clips bounding boxes to image boundaries, then applies visibility, box-size and sequence-length filters. By default, MOT17, MOT20 and GOT-10k supply training/validation data; LaSOT Person supplies test data. Training and validation are split by whole sequence at roughly 80/20, preventing a sequence from appearing in both. The main thresholds are visibility 0.15–1.0, minimum box size 16×24 pixels, box area at least 0.05% of the image, and at least 15 retained frames per sequence. The test split keeps sequence coverage by skipping the visibility and minimum-box-size filters, while still dropping invalid boxes.

`prepare.sh` does not copy images or write pre-cropped datasets. It creates lightweight `data/manifests/{train,val,test}_person.json` files containing source image paths, frame numbers, `[x,y,w,h]` boxes, visibility values and split membership. `PersonPairDataset` reads these manifests, loads frames during training, and samples template/search pairs from each track. It crops and normalizes templates to 128×128 and search images to 256×256, with training-time jitter, color changes and horizontal flips. Crops are generated in memory rather than stored as files.

```bash
# Inspect paths, annotations and retained sample counts without writing manifests.
./scripts/training/prepare.sh --dry-run
# If the summary is correct, write the three manifests.
./scripts/training/prepare.sh
```

To add or remove a source, edit `train_val_sources` or `test_sources` in `configs/prepare.toml`. To train with LaSOT, add it to the training/validation list. To protect existing manifests while trying changes, set `--set paths.output_manifest_dir=data/preview`. A new dataset format needs a scanner for its annotations and an entry in `scan_source()` in `tracking/data/scanners.py`; changing only the folder name is not enough.

Inspect the [source list and filters](../configs/prepare.toml) and run a dry run first. The scanner skips missing sources. Writing new manifests with incomplete data changes the split and can overwrite the original files in `data/manifests/`. Use `--set paths.output_manifest_dir=data/preview` to write a separate copy.

```bash
./scripts/training/prepare.sh --dry-run
# After checking the sources, generate the train, validation and test manifests.
./scripts/training/prepare.sh
```

### Train a Tiny student

Training uses both files in `weights/pretrained/`. The [default training recipe](../configs/finetune_s2t.toml) runs for 35 epochs. The selected checkpoint came from a 40-epoch run with the following overrides.

```bash
./scripts/training/train.sh \
  --set train.total_epochs=40 --set train.grad_accum_steps=1 \
  --set data.val_samples=3000 --set optimizer.head_lr=0.00032 \
  --set optimizer.backbone_lr=0.000065 --set loss.kd_feat_weight=0.5
```

The best pairwise validation IoU was **80.81% at epoch 36**. The LaSOT table measures performance over full video sequences.

![Tiny validation IoU across 40 epochs. The backbone was unfrozen at epoch 4 and validation IoU peaked at 80.81 percent at epoch 36.](figures/tiny-validation.svg)

New training runs write to `output/checkpoints/s2t/<run>/models/`. Pass a selected file to `--checkpoint`, or copy it into `weights/checkpoints/` and set `model.checkpoint` in `configs/vim_tiny.toml` to its filename. This keeps selected weights separate from the trainer's top-five checkpoint retention.

### Evaluate a tracker

The command below uses the earlier LaSOT thresholds. Replace `tiny` with `small` to evaluate Small or add `--no-guard` to disable recovery.

```bash
./scripts/evaluation/evaluate.sh tiny --no-skip \
  --sequences person-3 person-4 person-5 person-8 person-13 \
  --set mamba_sensor.dt_anomaly_thresh=2.5 \
  --set tracker.occlusion_guard.occ_score_thresh=0.45 \
  --set tracker.occlusion_guard.soft_occ_score_thresh=0.60 \
  --set tracker.occlusion_guard.recover_score_thresh=0.62 \
  --set tracker.occlusion_guard.velocity_damping=0.90 \
  --set 'tracker.occlusion_guard.search_scale_steps=[4.0,5.0,6.0]'
```

Evaluation writes per-sequence CSV and summary JSON files to `output/benchmarks/sot_eval/`. The raw datasets, logs, build artifacts and other weights are separate from the Tiny checkpoint. See the [project report](report/main.pdf).

## Benchmarks and reports

| Command | Purpose |
| --- | --- |
| `./scripts/evaluation/benchmark.sh tiny --video clip.mp4 --bbox 100 200 50 120` | Compare five inference presets on the same sequence. Adjust the box for your video. |
| `./scripts/evaluation/benchmark.sh upstream --upstream-root ../TrackingMamba-upstream` | Measure the original TrackingMamba tracker in its own Python environment |
| `./scripts/evaluation/analyze.sh` | Create tables and figures from available logs and benchmark files |
| `./scripts/evaluation/analyze.sh mx450` | Rebuild the project-specific report from its tagged MX450 runs and live display logs |

The five benchmark presets share the same checkpoint and initial box.

| Preset | What runs |
| --- | --- |
| Eager baseline | Synchronous inference on every frame |
| Optimized inference | CUDA Graph replay, template caching and asynchronous video I/O |
| Occlusion recovery | Optimized inference with the time-step sensor and occlusion recovery |
| Frame skipping | Optimized inference with the sensor and Kalman filter predictions on skipped frames |
| Recovery + skipping | Both occlusion recovery and adaptive frame skipping |

For the upstream comparison, set up a separate checkout following the [original installation instructions](https://github.com/KustTeamWQW/TrackingMamba). Point `--upstream-root` at that checkout and pass `--video` and `--bbox X Y W H` for your clip. The benchmark writes `upstream_bench.json` and `upstream_ref.json` under `output/benchmarks/upstream/`. Use `./scripts/evaluation/analyze.sh --upstream-parity-diff PIXELS` to report a measured maximum box difference.

Reports go to `output/benchmarks/`. The original experiment logs and videos are local research inputs. Missing paired videos cause the frame strip to be skipped.

## Attribution

The original model and paper are by Qingwang Wang, Liyao Zhou, Pengcheng Jin, Xin Qu, Hangwei Zhong, Haochen Song and Tao Shen. The measurements above are from this project's experiments.

- [TrackingMamba: Visual State Space Model for Object Tracking](https://doi.org/10.1109/JSTARS.2024.3458938), IEEE JSTARS, 2024
- [TrackingMambaV2: UAV visual object tracking in mountain jungle](https://doi.org/10.1109/MGRS.2026.3689819), IEEE Geoscience and Remote Sensing Magazine, 2026
- [Original TrackingMamba repository](https://github.com/KustTeamWQW/TrackingMamba) · [OSTrack](https://github.com/botaoye/OSTrack) · [Mamba](https://github.com/state-spaces/mamba) · [Vision Mamba](https://github.com/hustvl/Vim)
