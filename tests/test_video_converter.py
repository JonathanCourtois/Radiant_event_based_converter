# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Tests for the CLI helpers (video_converter.py) and live preprocessing.
# Run with:  uv run python -m tests.test_video_converter   (or: uv run pytest tests/)
# -----------------------------------------------------------------------------

import os
import tempfile

import cv2
import numpy as np

from radiant_evb.cli_convert import build_parser, main, resolve_output_path
from radiant_evb.cli_live import process_frame


def test_resolve_output_path_directory():
    with tempfile.TemporaryDirectory() as d:
        p = resolve_output_path(d, "some/dir/video.mp4", "channel", 29.97)
        assert os.path.dirname(p) == d
        assert p.endswith("EVB_video_channel_30.mp4")


def test_resolve_output_path_trailing_slash():
    with tempfile.TemporaryDirectory() as d:
        p = resolve_output_path(d + "/", "v.mp4", "polarity", 8)
        assert "EVB_v_polarity_8.mp4" in p


def test_resolve_output_path_file_passthrough():
    assert resolve_output_path("out.mp4", "v.mp4", "channel", 30) == "out.mp4"


def test_parser_defaults_and_flags():
    args = build_parser().parse_args(["in.mp4"])
    assert args.merge_method == "first_channel"
    assert args.multi_threshold is True
    assert args.save_spike_mat is False
    args = build_parser().parse_args(["in.mp4", "--no-multi-threshold", "--save-spike-mat", "--device", "cpu"])
    assert args.multi_threshold is False and args.save_spike_mat is True


def test_process_frame_identity():
    frame = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
    rgb, lp = process_frame(frame, blur_k=0, lp_alpha=0.0, lp_prev=None)
    assert lp is None
    assert np.array_equal(rgb, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def test_process_frame_ema_smooths():
    frame = np.zeros((16, 16, 3), np.uint8)
    frame[:, 8:] = 255
    rgb0, lp = process_frame(frame, blur_k=0, lp_alpha=0.5, lp_prev=None)
    assert lp is not None
    rgb1, _ = process_frame(np.zeros((16, 16, 3), np.uint8), blur_k=0, lp_alpha=0.5, lp_prev=lp)
    assert rgb1.mean() < rgb0.mean()  # EMA toward black decreases the mean


def test_convert_end_to_end_with_spike_export():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.mp4")
        w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 30, (32, 24))
        for i in range(10):
            f = np.full((24, 32, 3), 40, np.uint8)
            f[:, i : i + 5] = 200  # moving bright square -> events
            w.write(f)
        w.release()
        main(
            [
                src,
                "--output_path",
                d,
                "--merge_method",
                "channel",
                "--save-spike-mat",
                "--device",
                "cpu",
                "--noise_level",
                "0",
            ]
        )
        mp4s = [f for f in os.listdir(d) if f.startswith("EVB_") and f.endswith(".mp4")]
        npys = [f for f in os.listdir(d) if f.endswith("_spikes.npy")]
        assert len(mp4s) == 1 and len(npys) == 1
        spikes = np.load(os.path.join(d, npys[0]))  # full load: keeps the file handle closed
        assert spikes.shape == (10, 6, 24, 32)
        assert float(np.asarray(spikes).max()) > 0
        cap = cv2.VideoCapture(os.path.join(d, mp4s[0]))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
        cap.release()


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
