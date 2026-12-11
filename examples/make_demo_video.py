# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois
"""Generate a small synthetic demo video (moving bright square) in video_sources/demo.mp4.

The video_sources/ folder is git-ignored: only this script is tracked, the generated mp4 stays local.

Usage:  uv run python examples/make_demo_video.py
"""

import os

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "video_sources", "demo.mp4")


def main():
    w, h, n, fps = 128, 96, 60, 30
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {OUT}")
    for i in range(n):
        frame = np.full((h, w, 3), 30, np.uint8)
        x = int((w - 20) * i / max(n - 1, 1))
        frame[:, x : x + 20] = 220  # moving bright square -> events
        writer.write(frame)
    writer.release()
    print(f"wrote {os.path.normpath(OUT)} ({n} frames, {w}x{h} @ {fps} fps)")


if __name__ == "__main__":
    main()
