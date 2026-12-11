# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Date:     march 25, 2025
# Description: Give an event based camera converter for video RGB images.
# -----------------------------------------------------------------------------

import argparse
import os

import cv2
import numpy as np
import torch
import tqdm

from .camera import EventCamera, render_spike

MERGE_METHODS = ("first_channel", "polarity", "channel")


def get_cv2_infos(cap):
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0  # keep float (e.g. 29.97), fallback if unknown
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return frame_count, fps, width, height


def resolve_output_path(output_path, video_path, merge_method, fps):
    """Return the output .mp4 path. If output_path is a directory (or ends with a
    path separator), a file name is generated inside it."""
    if output_path is None:
        output_path = "./video_out/"
    if os.path.isdir(output_path) or output_path.endswith(("/", "\\")):
        os.makedirs(output_path, exist_ok=True)
        name = os.path.splitext(os.path.basename(video_path))[0]
        fps_label = int(round(fps))
        return os.path.join(output_path, f"EVB_{name}_{merge_method}_{fps_label}.mp4")
    return output_path


def merge_channel_to_polarity(spike_video_frames):
    # we can then choose to have a 2*x*y images shape merging pos/neg polarity
    pos_rgb = spike_video_frames[:, [0, 2, 4], :, :].sum(axis=1)
    neg_rgb = spike_video_frames[:, [1, 3, 5], :, :].sum(axis=1)
    spike_video_frames_rgb_merged = torch.stack([pos_rgb, neg_rgb], dim=1)
    return spike_video_frames_rgb_merged


def merge_polarity_to_rgb(spike_video_frames):
    # we can then choose to have a 3*x*y images shape with polarity merged in -min and +max
    red = spike_video_frames[:, 0, :, :] - spike_video_frames[:, 1, :, :]
    green = spike_video_frames[:, 2, :, :] - spike_video_frames[:, 3, :, :]
    blue = spike_video_frames[:, 4, :, :] - spike_video_frames[:, 5, :, :]
    spike_video_frames_rgb_merged = torch.stack([red, green, blue], dim=1)
    return spike_video_frames_rgb_merged


def convert_mp4_video(
    path_to_video, output_path=None, event_camera=None, merge_method="first_channel", args=None, device=None
):
    """
    Convert an RGB video file to an event-based-like mp4 video.

    Args:
        path_to_video: input video path.
        output_path: output .mp4 file, or a directory (a file name is then generated).
        event_camera: EventCamera instance; a default one is created if None.
        merge_method: "first_channel" | "polarity" | "channel" (visualization only).
        args: argparse namespace (uses args.fps, args.input_rate, args.save_spike_mat).
        device: torch device for the frames ("cpu"/"cuda"); None = auto.
    Returns:
        The output .mp4 path actually written.
    """
    if merge_method not in MERGE_METHODS:
        raise ValueError(f"merge_method {merge_method} not supported. Choose from {MERGE_METHODS}")

    # Open the video file
    if not os.path.exists(path_to_video):
        raise FileNotFoundError(f"Video not found: {path_to_video}")
    cap = cv2.VideoCapture(path_to_video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path_to_video}")
    frame_count, fps, width, height = get_cv2_infos(cap)
    print(f"Video informations: {frame_count} frames, {fps} fps, {width}x{height} pixels\nPath: {path_to_video}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if event_camera is None:
        event_camera = EventCamera(
            threshold=0.1, input_resolution=(3, height, width), noise_level=0.1, device=str(device)
        )
        print("No event camera provided, using default event camera.")

    # Check FPS
    if args is not None and args.fps is not None:
        fps = args.fps
        print(f"Using custom fps: {fps}")

    input_rate = getattr(args, "input_rate", None)
    if input_rate is not None and input_rate < 1:
        raise ValueError("input_rate must be greater than 1.")

    out_path = resolve_output_path(output_path, path_to_video, merge_method, fps)
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {out_path}")

    # Optional raw spike matrix export (memory-mapped .npy, shape (N, 2C, H, W))
    save_spike_mat = bool(getattr(args, "save_spike_mat", False))
    spike_memmap = None
    spike_frames = []  # fallback if frame_count is unknown
    spike_path = None
    if save_spike_mat:
        spike_path = os.path.splitext(out_path)[0] + "_spikes.npy"
        n_channels = event_camera.spike.shape[0]
        if frame_count > 0:
            spike_memmap = np.lib.format.open_memmap(
                spike_path, mode="w+", dtype=np.float32, shape=(frame_count, n_channels, height, width)
            )
        print(f"Spike matrix will be saved to: {spike_path}")

    ret = True
    i = 0
    written = 0
    with torch.no_grad():
        with tqdm.tqdm(total=frame_count) as pbar:
            while ret:
                ret, image = cap.read()  # image is a numpy array with shape (height, width, 3)
                if input_rate is not None and i % input_rate != 0:
                    # Skip some frames to match the event frequency of an ideal video
                    i += 1
                    pbar.update(1)
                    continue
                if not ret:
                    break

                image = torch.from_numpy(image.transpose(2, 0, 1)).float().to(device)
                event_camera.update(image)
                spike_mat = event_camera.spike

                if spike_memmap is not None:
                    spike_memmap[written] = spike_mat.detach().cpu().numpy()
                elif save_spike_mat:
                    spike_frames.append(spike_mat.detach().cpu().clone())

                if merge_method == "first_channel":
                    # v1.0 behavior: only the first color channel (R) drives pos/neg polarity
                    rgb_out = event_camera.out_rgb()
                elif merge_method == "polarity":
                    # channels summed into polarity ("c_to_p")
                    c_to_p = merge_channel_to_polarity(spike_mat.unsqueeze(0)).squeeze(0)
                    rgb_out = render_spike(c_to_p, color="blue", spike_mat_max=event_camera.spike_mat_max)
                else:  # "channel"
                    # polarity merged back into RGB channels ("p_to_c"), gradient mode
                    rgb_out = render_spike(spike_mat, color="grad", spike_mat_max=event_camera.spike_mat_max)

                out.write(rgb_out.cpu().numpy().astype(np.uint8))
                i += 1
                written += 1
                pbar.update(1)
            cap.release()
            cv2.destroyAllWindows()
            pbar.close()

        out.release()

    if spike_memmap is not None:
        spike_memmap.flush()
        spike_memmap._mmap.close()  # release the file handle (required on Windows before delete/rename)
        del spike_memmap
    elif save_spike_mat and spike_frames:
        np.save(spike_path, torch.stack(spike_frames).numpy())

    print(f"Output video written to: {out_path}")
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert an RGB video to an event-based-like video.")
    parser.add_argument("video_path", type=str, help="Path to the video to convert.")
    parser.add_argument(
        "--output_path",
        type=str,
        default="./video_out/",
        help="Output .mp4 file, or a directory where the output file is generated (default: ./video_out/).",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.3, help="Event camera threshold (log-intensity variation)."
    )
    parser.add_argument(
        "--noise_level", type=float, default=0.8, help="Std of the additive gaussian noise (0 = no noise)."
    )
    parser.add_argument(
        "--merge_method",
        type=str,
        default="first_channel",
        choices=MERGE_METHODS,
        help='Visualization: "first_channel" (R channel polarity), "polarity" (channels summed to pos/neg), "channel" (polarity merged to RGB, gradient).',
    )
    parser.add_argument("--fps", type=int, default=None, help="Fps of the output video (default: input video fps).")
    parser.add_argument(
        "--input_rate", type=int, default=None, help="Convert only every n-th input frame (default: all frames)."
    )
    parser.add_argument(
        "--save-spike-mat",
        dest="save_spike_mat",
        action="store_true",
        help="Also save the raw spike matrix to a memory-mapped .npy file next to the output video.",
    )
    parser.add_argument(
        "--multi-threshold",
        dest="multi_threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Spike amplitude = number of thresholds crossed (default: enabled; use --no-multi-threshold for binary spikes).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device for the conversion (default: auto).",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.threshold <= 0:
        parser.error("--threshold must be > 0")
    if args.noise_level < 0:
        parser.error("--noise_level must be >= 0")
    if args.input_rate is not None and args.input_rate < 1:
        parser.error("--input_rate must be >= 1")
    if not os.path.exists(args.video_path):
        raise FileNotFoundError(f"Video not found: {args.video_path}")

    device = None
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("--device cuda requested but CUDA is not available")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video_path}")
    frame_count, fps, width, height = get_cv2_infos(cap)
    cap.release()

    fps = args.fps if args.fps is not None else fps
    out_path = resolve_output_path(args.output_path, args.video_path, args.merge_method, fps)
    event_camera = EventCamera(
        threshold=args.threshold,
        input_resolution=(3, height, width),
        noise_level=args.noise_level,
        multi_threshold=args.multi_threshold,
        device=device,
    )

    convert_mp4_video(
        args.video_path,
        output_path=out_path,
        event_camera=event_camera,
        merge_method=args.merge_method,
        args=args,
        device=device,
    )


if __name__ == "__main__":
    main()
