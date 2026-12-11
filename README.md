# Radiant EVB Model

[![CI](https://github.com/JonathanCourtois/Radiant_event_based_converter/actions/workflows/ci.yml/badge.svg)](https://github.com/JonathanCourtois/Radiant_event_based_converter/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

An **event-based camera converter for RGB video**: it turns a standard RGB video (or a live USB camera stream) into an **event-based representation**, simulating a DVS/DAVIS-like event camera.

```
RGB frame (C,H,W) ──► EventCamera ──► spike tensor (2C,H,W) ──► render_spike ──► EVB video (mp4)
                     log-intensity       pos/neg channels         blue/white/grad
                     vs reference map    (ON/OFF events)
                     ± threshold θ
```

## How it works

Each pixel keeps a reference log-intensity (`grid_map`). For every new frame, `log(I)` is compared to the reference: if the difference exceeds `+threshold`, a **positive event** is emitted; below `-threshold`, a **negative event**. The spike tensor has `2C` channels, interleaved pos/neg per RGB channel: `[R+, R-, G+, G-, B+, B-]`. With `multi_threshold=True`, the spike amplitude is the number of thresholds crossed (non-binary spikes). Optionally, gaussian noise (`noise_level`) is added to the input before the log scale. The very first frame only initializes the reference and emits no event (see `EventCamera.reset()`).

## Installation

Requires Python >= 3.12.

```bash
# recommended: uv (https://docs.astral.sh/uv/)
git clone https://github.com/JonathanCourtois/Radiant_event_based_converter.git
cd Radiant_event_based_converter
uv sync --locked     # deps + the radiant_evb package (editable) + dev tools (pytest, ruff)

# alternative: pip
pip install .        # installs the radiant_evb package and the evb-* commands
```

Three commands are provided (also as `python -m radiant_evb <cmd> ...`):

| command       | description                                            |
|---------------|--------------------------------------------------------|
| `evb-convert` | convert an RGB video file to an event-based-like video |
| `evb-live`    | live interactive event-based viewer from a USB camera |
| `evb-probe`   | list the available camera indices                     |

## Quickstart: convert a video

Generate a small demo video (`video_sources/` is git-ignored, the generated file stays local):

```bash
uv run python examples/make_demo_video.py    # writes video_sources/demo.mp4
```

Convert it:

```bash
uv run evb-convert video_sources/demo.mp4 --merge_method channel
# -> video_out/EVB_demo_channel_30.mp4
```

Options (same as `evb-convert --help`):

```text
usage: evb-convert [-h] [--output_path OUTPUT_PATH] [--threshold THRESHOLD] [--noise_level NOISE_LEVEL]
                   [--merge_method {first_channel,polarity,channel}] [--fps FPS] [--input_rate INPUT_RATE]
                   [--save-spike-mat] [--multi-threshold | --no-multi-threshold] [--device {auto,cpu,cuda}]
                   video_path
```

| option | default | description |
|---|---|---|
| `video_path` | — | input video (positional argument) |
| `--output_path` | `./video_out/` | output `.mp4` file, or a directory (a name `EVB_<video>_<merge>_<fps>.mp4` is generated inside) |
| `--threshold` | `0.3` | event threshold θ on log-intensity variation (must be > 0) |
| `--noise_level` | `0.8` | std of the additive gaussian noise (0 = no noise) |
| `--merge_method` | `first_channel` | visualization: `first_channel` (only the R channel drives pos/neg), `polarity` (RGB channels summed into pos/neg), `channel` (polarity merged back into RGB, gradient) |
| `--fps` | input fps | fps of the output video |
| `--input_rate` | all frames | convert only every n-th input frame |
| `--save-spike-mat` | off | also save the raw spike matrix to `<output>_spikes.npy` (memory-mapped, shape `(N, 6, H, W)`, float32) |
| `--multi-threshold` / `--no-multi-threshold` | on | spike amplitude = number of thresholds crossed, or binary 0/1 spikes |
| `--device` | `auto` | torch device: `auto`, `cpu` or `cuda` |

More examples:

```bash
# gradient visualization + raw spike export
uv run evb-convert video_sources/demo.mp4 --merge_method channel --save-spike-mat

# slower output, sub-sampled input, forced CPU
uv run evb-convert video_sources/demo.mp4 --merge_method polarity --fps 8 --input_rate 3 --device cpu
```

Load the exported spike matrix:

```python
import numpy as np

spikes = np.load("video_out/EVB_demo_channel_30_spikes.npy", mmap_mode="r")  # (N, 6, H, W)
```
## Live USB camera (interactive)

```bash
uv run evb-probe                          # find your camera index (tries 0..10 by default)
uv run evb-live --camera 0 --output ./video_out
```

`evb-live` options (same as `evb-live --help`): `--camera` (default 0), `--output` (default `./video_out`), `--threshold` (0.3), `--noise` (0.8), `--fps` (default: camera fps).

Interactive controls:

- **Mouse** — on-screen buttons at the top-right of the window: `VIEW`/`EVB` toggles the RGB preview vs the event view, `<` / `>` cycle the visualization mode, `REC` starts/stops recording.
- **Keyboard** — `q` quit, `SPACE` toggle recording, `v` toggle RGB/EVB view, `m` cycle visualization mode (`blue` → `white` → `grad`), `y` / `r` threshold +/-, `n` / `b` noise +/-.
- **Sliders (trackbars)** — `threshold` (0..1000 → 0..2.0), `noise` (0..1000 → 0..2.0), `blur` (spatial gaussian kernel, 0..31 forced odd, 0 = off), `lp_alpha` (temporal EMA low-pass, 0..1000 → 0.0..1.0, 0 = off), `scale` (preview zoom, 100..300 → 1.0..3.0).

Recordings are saved to `--output` as `evb_record_YYYYmmdd_HHMMSS_<merge>.mp4`, at the **original camera resolution** (not the scaled preview).

Visualization modes (`render_spike`, colors are RGB):

| mode    | background | positive events            | negative events            |
|---------|------------|----------------------------|----------------------------|
| `blue`  | black      | white                      | orange                     |
| `white` | white      | blue                       | red                        |
| `grad`  | black      | gray 128..255 (normalized) | gray 0..127 (normalized)   |

![RGB mode](img_src/rgb_mode.png)
![Blue mode](img_src/bue_mode.png)
![White mode](img_src/white_mode.png)
## Use as a library

```python
import cv2
import torch
from radiant_evb import EventCamera

cam = EventCamera(
    threshold=0.3, input_resolution=(3, 480, 640), noise_level=0.8, multi_threshold=True
)  # device: "auto" (cuda if available)

cap = cv2.VideoCapture("video_sources/demo.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(rgb).permute(2, 0, 1).float()  # (C, H, W)
    cam.update(img)  # first frame: initializes the reference, no spikes
    spikes = cam.spike  # (6, H, W): [R+, R-, G+, G-, B+, B-]
    vis = cam.out_rgb(color="grad")  # (H, W, 3) visualization
```

Backward compatibility: `from radiant_evb import cam_evb` (alias of `EventCamera`) still works, and the old root scripts `video_converter.py`, `live_converter.py`, `list_cameras_probe.py` still run (they emit a `DeprecationWarning` and forward to `evb-convert` / `evb-live` / `evb-probe`).

## Repository layout

```
src/radiant_evb/        installable package: camera.py (EventCamera, render_spike), cli_convert.py, cli_live.py, probe.py, __main__.py
src/                    backward-compat shims (src.camera_eventbased, src)
tests/                  unit tests (pytest)
examples/               demo scripts (make_demo_video.py)
video_converter.py      deprecated wrapper -> evb-convert
live_converter.py       deprecated wrapper -> evb-live
list_cameras_probe.py  deprecated wrapper -> evb-probe
img_src/                screenshots used in this README
LICENSE                 Apache-2.0
CITATION.cff            citation metadata (GitHub "Cite this repository" button)
```

## Tests & development

```bash
uv sync --locked
uv run pre-commit install     # git hooks: ruff check --fix, ruff format, whitespace, large-file guard
uv run ruff check .
uv run ruff format --check .
uv run pytest                  # unit tests
```

CI (GitHub Actions) runs `ruff check`, `ruff format --check` and `pytest` on Python 3.12/3.13 × Ubuntu/Windows on every push and pull request — see [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, commit conventions and PR guidelines.

## Citation

If you use this event-based converter in your work, please cite:

```bibtex
@article{courtois2025spiking,
  title   = {Spiking monocular event based 6D pose estimation for space application},
  author  = {Courtois, Jonathan and Miramond, Benoît and Pegatoquet, Alain},
  journal = {arXiv preprint arXiv:2501.02916},
  year    = {2025}
}
```

A `CITATION.cff` file is also provided at the repo root (it powers the GitHub "Cite this repository" button).

## Community

- [CONTRIBUTING.md](CONTRIBUTING.md) — dev setup, checks, commit conventions, PR guidelines
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Contributor Covenant 2.1
- [SECURITY.md](SECURITY.md) — how to report a vulnerability privately

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
Copyright (c) 2025 Jonathan Courtois. Every source file carries an `SPDX-License-Identifier: Apache-2.0` header.
