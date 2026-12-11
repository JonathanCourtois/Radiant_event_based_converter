# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Unit tests for the cam_evb event-based camera model.
# Run with:  uv run python -m tests.test_camera_eventbased   (or: uv run pytest tests/)
# -----------------------------------------------------------------------------

import math

import torch

from radiant_evb import EventCamera, cam_evb, render_spike


def make_cam(multi_threshold=False, threshold=0.1, noise_level=None):
    return EventCamera(threshold=threshold,
                       input_resolution=(3, 8, 8),
                       noise_level=noise_level,
                       multi_threshold=multi_threshold)


def test_first_frame_initializes_without_spikes():
    cam = make_cam()
    cam.update(torch.rand(3, 8, 8) * 200 + 10)
    assert float(cam.spike.sum()) == 0.0


def test_no_spike_for_constant_frame():
    cam = make_cam()
    img = torch.full((3, 8, 8), 100.0)
    cam.update(img)
    cam.update(img)
    assert float(cam.spike.sum()) == 0.0


def test_positive_spike_on_intensity_increase():
    cam = make_cam()
    cam.update(torch.full((3, 8, 8), 100.0))
    cam.update(torch.full((3, 8, 8), 200.0))  # log(2) ~= 0.69 > 0.1
    assert float(cam.spike[0::2].sum()) > 0
    assert float(cam.spike[1::2].sum()) == 0


def test_negative_spike_on_intensity_decrease():
    cam = make_cam()
    cam.update(torch.full((3, 8, 8), 100.0))
    cam.update(torch.full((3, 8, 8), 50.0))  # log(0.5) ~= -0.69 < -0.1
    assert float(cam.spike[1::2].sum()) > 0
    assert float(cam.spike[0::2].sum()) == 0


def test_input_tensor_is_not_mutated():
    cam = make_cam()
    img = torch.zeros(3, 8, 8)  # zeros would give log(0) = -inf if mutated in place
    before = img.clone()
    cam.update(img)
    assert torch.equal(img, before)
    assert not torch.isnan(cam.grid_map).any()


def test_multi_threshold_amplitude():
    cam = make_cam(multi_threshold=True)
    cam.update(torch.full((3, 8, 8), 10.0))
    cam.update(torch.full((3, 8, 8), 1000.0))  # log(100) ~= 4.6 -> ~46 thresholds crossed
    assert float(cam.spike.max()) > 1.0


def test_reset():
    cam = make_cam()
    cam.update(torch.full((3, 8, 8), 100.0))
    cam.reset()
    assert float(cam.spike.sum()) == 0.0
    cam.update(torch.full((3, 8, 8), 100.0))  # re-initializes, still no spike
    assert float(cam.spike.sum()) == 0.0


def test_render_grad_without_division_by_zero():
    cam = make_cam(multi_threshold=True)
    cam.update(torch.full((3, 8, 8), 100.0))  # init frame: spike_mat_max stays 0.0
    rgb = cam.convert_event_frame_to_RGB(color="grad")
    assert tuple(rgb.shape) == (8, 8, 3)
    assert not torch.isnan(rgb.float()).any()


def test_alias_cam_evb_still_works():
    assert cam_evb is EventCamera


def test_multi_threshold_amplitude_matches_formula():
    cam = make_cam(multi_threshold=True, threshold=0.5)
    cam.update(torch.full((3, 8, 8), 100.0))
    cam.update(torch.full((3, 8, 8), 100.0 * math.exp(1.3)))  # log diff = 1.3
    expected = 1.3 // 0.5  # 2.0
    assert torch.allclose(cam.spike[0::2], torch.full((3, 8, 8), expected, dtype=cam.spike.dtype))


def test_render_spike_pure_function():
    spike = torch.zeros(6, 8, 8)
    spike[0, 2, 3] = 1  # positive event on channel R
    spike[1, 4, 5] = 1  # negative event on channel R
    img = render_spike(spike, color="blue")
    assert tuple(img.shape) == (8, 8, 3) and img.dtype == torch.uint8
    assert tuple(img[2, 3].tolist()) == (255, 255, 255)
    assert tuple(img[4, 5].tolist()) == (225, 105, 64)
    grad = render_spike(spike, color="grad", spike_mat_max=1.0)
    assert tuple(grad.shape) == (8, 8, 3)
    assert grad[2, 3, 0] > 128 and grad[4, 5, 0] < 128


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(fns) - failed}/{len(fns)} tests passed")
    raise SystemExit(1 if failed else 0)
