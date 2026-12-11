# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Date:     october 25, 2025
# Description: live converter of usb camera to event based like video.
# -----------------------------------------------------------------------------

import argparse
import os
import time

import cv2
import numpy as np
import torch

from .camera import EventCamera


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def button_rects(w):
    """Geometry (x0, y0, x1, y1) of the 4 on-screen buttons (view, prev, rec, next)
    drawn at the top-right of an image of width `w` (image/window coordinates).
    Single source of truth shared by the mouse callback and the renderer."""
    btn_w = 70
    btn_h = 30
    spacing = 8
    x1 = w - 10 - (btn_w * 4 + spacing * 3)
    y1 = 10
    return {
        "view": (x1, y1, x1 + btn_w, y1 + btn_h),
        "prev": (x1 + (btn_w + spacing), y1, x1 + (btn_w + spacing) + btn_w, y1 + btn_h),
        "rec": (x1 + (btn_w + spacing) * 2, y1, x1 + (btn_w + spacing) * 2 + btn_w, y1 + btn_h),
        "next": (x1 + (btn_w + spacing) * 3, y1, x1 + (btn_w + spacing) * 3 + btn_w, y1 + btn_h),
    }


def process_frame(frame_bgr, blur_k: int = 0, lp_alpha: float = 0.0, lp_prev=None):
    """Preprocess one BGR camera frame: convert to RGB, optional spatial Gaussian blur
    and temporal EMA low-pass. Pure/testable helper.

    Args:
        frame_bgr: (H, W, 3) uint8 BGR frame from OpenCV.
        blur_k: Gaussian kernel size (forced odd); 0 = no blur.
        lp_alpha: EMA alpha in [0, 1]; 0 = disabled (lp_prev is reset to None).
        lp_prev: previous EMA state (float array) or None.
    Returns:
        (rgb_uint8, new_lp_prev): filtered RGB uint8 frame and the new EMA state.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if blur_k > 0:
        if blur_k % 2 == 0:
            blur_k += 1  # Gaussian kernel must be odd
        rgb = cv2.GaussianBlur(rgb, (blur_k, blur_k), 0)
    if lp_alpha > 0.0:
        if lp_prev is None:
            lp_prev = rgb.astype(np.float32)
        else:
            # EMA: new = alpha*prev + (1-alpha)*current (alpha closer to 1 => more smoothing)
            lp_prev = lp_alpha * lp_prev.astype(np.float32) + (1.0 - lp_alpha) * rgb.astype(np.float32)
        rgb = np.clip(lp_prev, 0, 255).astype(np.uint8)
    else:
        lp_prev = None  # reset when the low-pass is disabled
    return rgb, lp_prev


def run_camera(
    camera_index: int = 0,
    output_dir: str = "./video_out",
    initial_threshold: float = 0.3,
    initial_noise: float = 0.8,
    merge_methods=None,
    multi_threshold: bool = False,
    target_fps: int | None = None,
):
    """
    Open a USB camera, feed frames to cam_evb, show the result and accept keyboard commands:
      q : quit
      SPACE : toggle recording
      m : cycle merge method (visualization color)
      y : increase threshold
      r : decrease threshold
      n : increase noise
      b : decrease noise
    """
    if merge_methods is None:
        merge_methods = ["blue", "white", "grad"]

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    # Try to get camera properties
    cam_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    cam_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    cam_fps = int(cap.get(cv2.CAP_PROP_FPS) or 30)
    fps = target_fps or cam_fps or 30

    os.makedirs(output_dir, exist_ok=True)

    # Initialize event camera
    input_resolution = (3, cam_height, cam_width)
    event_camera = EventCamera(
        threshold=initial_threshold,
        input_resolution=input_resolution,
        noise_level=initial_noise,
        multi_threshold=multi_threshold,
    )

    merge_idx = 0
    recording = False
    writer = None

    window_name = "EVB Live"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Trackbar parameters
    max_threshold_val = 2.0  # trackbar maps 0..1000 -> 0..max_threshold_val
    max_noise_val = 2.0  # trackbar maps 0..1000 -> 0..max_noise_val

    # create trackbars: threshold (0..1000), noise (0..1000)
    thr_init_pos = int(clamp(initial_threshold, 0.0, max_threshold_val) / max_threshold_val * 1000)
    cv2.createTrackbar("threshold", window_name, thr_init_pos, 1000, lambda x: None)
    noise_init_pos = int(
        clamp(initial_noise if initial_noise is not None else 0.0, 0.0, max_noise_val) / max_noise_val * 1000
    )
    cv2.createTrackbar("noise", window_name, noise_init_pos, 1000, lambda x: None)
    # spatial blur kernel size (0..31 -> odd sizes, 0 = no blur)
    cv2.createTrackbar("blur", window_name, 0, 31, lambda x: None)
    # temporal low-pass alpha (0..1000 -> 0.0..1.0) alpha close to 1 -> more smoothing
    cv2.createTrackbar("lp_alpha", window_name, 0, 1000, lambda x: None)
    # display scale (pos/100 -> 0.01 .. 3.00), default 100 => 1.0
    cv2.createTrackbar("scale", window_name, 100, 300, lambda x: None)

    # control state shared with mouse callback
    control_state = {
        "merge_idx": merge_idx,
        "recording": recording,
        "img_size": (cam_width, cam_height),
        "lp_prev": None,
        "view_rgb": False,
    }

    # mouse callback: toggle recording or change merge index based on click location
    def mouse_callback(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        w, _ = control_state.get("img_size", (cam_width, cam_height))
        rects = button_rects(w)

        def inside(r, px, py):
            return px >= r[0] and px <= r[2] and py >= r[1] and py <= r[3]

        if inside(rects["prev"], x, y):
            # previous merge
            control_state["merge_idx"] = (control_state["merge_idx"] - 1) % len(merge_methods)
        elif inside(rects["next"], x, y):
            control_state["merge_idx"] = (control_state["merge_idx"] + 1) % len(merge_methods)
        elif inside(rects["rec"], x, y):
            control_state["recording"] = not control_state["recording"]
        elif inside(rects["view"], x, y):
            control_state["view_rgb"] = not control_state["view_rgb"]

    cv2.setMouseCallback(window_name, mouse_callback)

    print(
        "Controls: q=quit, SPACE=toggle record, or click the on-screen buttons (Prev / REC / Next). Use sliders for threshold/noise."
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera")
                break

            # Apply spatial (blur) and temporal (EMA low-pass) filtering based on trackbars
            blur_k = cv2.getTrackbarPos("blur", window_name)
            lp_alpha = cv2.getTrackbarPos("lp_alpha", window_name) / 1000.0
            rgb, control_state["lp_prev"] = process_frame(
                frame, blur_k=blur_k, lp_alpha=lp_alpha, lp_prev=control_state.get("lp_prev")
            )

            # Prepare tensor (C,H,W) float on correct device
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).to(event_camera.device).float()
            img_t = img_t.clamp_min(1e-6)  # avoid zeros for log (no in-place mutation)

            # Update event camera
            event_camera.update(img_t)

            # Get visualization as RGB image (H,W,3)
            vis = event_camera.out_rgb(color=merge_methods[merge_idx])

            # vis might be a torch tensor; convert to numpy uint8 BGR for OpenCV
            if isinstance(vis, torch.Tensor):
                vis_np = vis.detach().cpu().numpy()
                # If shape is (H,W,3) keep, if (C,H,W) adapt
                if vis_np.ndim == 3 and vis_np.shape[0] in (1, 2, 3):
                    # transpose to H,W,C
                    vis_np = np.transpose(vis_np, (1, 2, 0))
            else:
                vis_np = np.array(vis)

            # Ensure dtype and range
            vis_np = np.nan_to_num(vis_np)
            vis_np = np.clip(vis_np, 0, 255).astype(np.uint8)

            # If vis is RGB, convert to BGR for display
            if vis_np.shape[2] == 3:
                vis_display = cv2.cvtColor(vis_np, cv2.COLOR_RGB2BGR)
            else:
                vis_display = vis_np

            # Read trackbar positions for numeric parameters
            thr_pos = cv2.getTrackbarPos("threshold", window_name)
            noise_pos = cv2.getTrackbarPos("noise", window_name)

            # map trackbar values to real parameters
            event_camera.threshold = float(thr_pos) / 1000.0 * max_threshold_val
            noise_val = float(noise_pos) / 1000.0 * max_noise_val
            event_camera.noise = noise_val if noise_val > 0.0 else 0.0

            # Read merge and recording state from control_state
            merge_idx = control_state["merge_idx"]
            recording = control_state["recording"]

            # Prepare RGB display image
            rgb_display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Choose which image to show: EVB visualization or RGB
            display_img = rgb_display if control_state.get("view_rgb") else vis_display

            # apply display scaling
            scale_pos = cv2.getTrackbarPos("scale", window_name)
            scale = float(scale_pos) / 100.0 if scale_pos > 0 else 1.0
            if scale <= 0:
                scale = 1.0

            scaled = cv2.resize(display_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

            # store current image size for mouse callback geometry (window coordinates)
            control_state["img_size"] = (scaled.shape[1], scaled.shape[0])

            # Overlay status text on scaled image
            status = f"merge={merge_methods[merge_idx]} thr={event_camera.threshold:.3f} noise={event_camera.noise:.3f} rec={'ON' if recording else 'OFF'} view={'RGB' if control_state.get('view_rgb') else 'EVB'} scale={scale:.2f}"
            cv2.putText(scaled, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # draw On-screen buttons (VIEW Prev REC Next) at top-right using scaled image geometry
            rects = button_rects(scaled.shape[1])
            view_rect, prev_rect, rec_rect, next_rect = rects["view"], rects["prev"], rects["rec"], rects["next"]

            view_color = (120, 120, 255) if control_state.get("view_rgb") else (200, 200, 200)
            cv2.rectangle(scaled, (view_rect[0], view_rect[1]), (view_rect[2], view_rect[3]), view_color, -1)
            cv2.rectangle(scaled, (prev_rect[0], prev_rect[1]), (prev_rect[2], prev_rect[3]), (200, 200, 200), -1)
            rec_color = (0, 0, 255) if recording else (50, 200, 50)
            cv2.rectangle(scaled, (rec_rect[0], rec_rect[1]), (rec_rect[2], rec_rect[3]), rec_color, -1)
            cv2.rectangle(scaled, (next_rect[0], next_rect[1]), (next_rect[2], next_rect[3]), (200, 200, 200), -1)

            cv2.putText(
                scaled,
                "VIEW" if control_state.get("view_rgb") else "EVB",
                (view_rect[0] + 8, view_rect[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )
            cv2.putText(
                scaled, "<", (prev_rect[0] + 24, prev_rect[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
            )
            cv2.putText(
                scaled, "REC", (rec_rect[0] + 10, rec_rect[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.putText(
                scaled, ">", (next_rect[0] + 26, next_rect[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
            )

            cv2.imshow(window_name, scaled)

            # Handle recording
            if recording:
                if writer is None:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    out_name = os.path.join(output_dir, f"evb_record_{ts}_{merge_methods[merge_idx]}.mp4")
                    # construct fourcc manually to avoid static analysis issues
                    fourcc = ord("m") | (ord("p") << 8) | (ord("4") << 16) | (ord("v") << 24)
                    writer = cv2.VideoWriter(out_name, fourcc, fps, (display_img.shape[1], display_img.shape[0]))
                    if not writer.isOpened():
                        print(f"Failed to open video writer for {out_name}")
                        writer = None
                if writer is not None:
                    writer.write(display_img)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                # print(key)
                if key == ord("q"):
                    break
                elif key == 32:  # space
                    # toggle recording and update control_state
                    control_state["recording"] = not control_state["recording"]
                    recording = control_state["recording"]
                    if not recording and writer is not None:
                        writer.release()
                        writer = None
                    print(f"Recording {'started' if recording else 'stopped'}")
                elif key == ord("m"):
                    control_state["merge_idx"] = (control_state["merge_idx"] + 1) % len(merge_methods)
                    merge_idx = control_state["merge_idx"]
                    print(f"merge -> {merge_methods[merge_idx]}")
                elif key == ord("v"):
                    control_state["view_rgb"] = not control_state["view_rgb"]
                    print(f"view -> {'RGB' if control_state['view_rgb'] else 'EVB'}")
                elif key == ord("y"):
                    event_camera.threshold = float(event_camera.threshold) + 0.01
                    print(f"threshold -> {event_camera.threshold}")
                elif key == ord("r"):
                    event_camera.threshold = float(event_camera.threshold) - 0.01
                    event_camera.threshold = clamp(event_camera.threshold, 0.0, 10.0)
                    print(f"threshold -> {event_camera.threshold}")
                elif key == ord("n"):
                    if event_camera.noise is None:
                        event_camera.noise = 0.0
                    event_camera.noise = float(event_camera.noise) + 0.01
                    print(f"noise -> {event_camera.noise}")
                elif key == ord("b"):
                    if event_camera.noise is None:
                        event_camera.noise = 0.0
                    event_camera.noise = float(event_camera.noise) - 0.01
                    event_camera.noise = clamp(event_camera.noise, 0.0, 100.0)
                    print(f"noise -> {event_camera.noise}")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live USB camera to event-based converter")
    parser.add_argument("--camera", type=int, default=0, help="Camera index for cv2.VideoCapture")
    parser.add_argument("--output", type=str, default="./video_out", help="Output directory for recordings")
    parser.add_argument("--threshold", type=float, default=0.3, help="Initial threshold")
    parser.add_argument("--noise", type=float, default=0.8, help="Initial noise level")
    parser.add_argument("--fps", type=int, default=None, help="Target fps for recording (defaults to camera fps)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_camera(
        camera_index=args.camera,
        output_dir=args.output,
        initial_threshold=args.threshold,
        initial_noise=args.noise,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
