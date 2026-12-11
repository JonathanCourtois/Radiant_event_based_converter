# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Probe available USB camera indices with OpenCV.
# -----------------------------------------------------------------------------

import argparse

import cv2


def probe_cameras(max_index=10, test_frame=True):
    available = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue

        info = {"index": i}
        # try to read a frame to confirm functionality
        if test_frame:
            ret, frame = cap.read()
            info["works"] = bool(ret)
            if ret and frame is not None:
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                info["fps"] = cap.get(cv2.CAP_PROP_FPS)
        else:
            info["works"] = True

        available.append(info)
        cap.release()
    return available


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe available camera indices with OpenCV.")
    parser.add_argument("--max-index", type=int, default=10, help="Highest camera index to try (default: 10).")
    parser.add_argument(
        "--no-frame",
        dest="test_frame",
        action="store_false",
        help="Do not try to read a frame, only check that the camera opens.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cams = probe_cameras(max_index=args.max_index, test_frame=args.test_frame)
    if not cams:
        print(f"No cameras found (tried indices 0..{args.max_index}).")
    else:
        print("Found cameras:")
        for c in cams:
            print(
                f" index={c['index']} works={c['works']} size={c.get('width', '?')}x{c.get('height', '?')} fps={c.get('fps', '?')}"
            )


if __name__ == "__main__":
    main()
