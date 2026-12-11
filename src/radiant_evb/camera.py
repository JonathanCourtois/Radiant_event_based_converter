# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Date:     march 25, 2025
# Description: Give an event based camera converter for video RGB images.
# -----------------------------------------------------------------------------

import torch

# Visualization modes for render_spike()
COLOR_MODES = ("blue", "white", "grad")


def render_spike(spike: torch.Tensor, color: str = "blue", spike_mat_max: float = 1.0) -> torch.Tensor:
    """
    Render a spike tensor to an RGB image of shape (H, W, 3). Pure function (no camera state).

    Args:
        spike: spike tensor of shape (2C, H, W) with interleaved pos/neg channels
               (channel 2i = positive of input channel i, 2i+1 = negative of channel i),
               or (2, H, W) for a single-channel camera.
        color: "blue" (black background, white pos / orange neg), "white" (white background,
               red pos / blue neg), "grad" (grayscale gradient: pos -> 128..255, neg -> 0..127,
               normalized by spike_mat_max; requires a 2C-channel spike).
        spike_mat_max: max spike amplitude, used to normalize the "grad" mode.
    Returns:
        torch.Tensor of shape (H, W, 3); uint8 for "blue"/"white", float32 for "grad".
    """
    if color == "white":
        background = 255
        c_pos = (0, 0, 255)
        c_neg = (255, 0, 0)
    elif color == "grad":
        background = 0
        c_pos = (255, 255, 255)
        c_neg = (225, 105, 64)
    else:  # "blue"
        background = 0
        c_pos = (255, 255, 255)
        c_neg = (225, 105, 64)

    x = spike.shape[-2]
    y = spike.shape[-1]
    if color == "grad":
        # pos events -> 128..255, neg events -> 0..127 (requires a 2C-channel spike)
        pos_rgb = spike[[0, 2, 4], :, :]
        neg_rgb = spike[[1, 3, 5], :, :]
        merge_rgb = pos_rgb - neg_rgb
        denom = max(spike_mat_max, 1e-6)  # guard against division by zero
        merge_rgb[merge_rgb > 0] = merge_rgb[merge_rgb > 0] / denom * 127 + 128
        merge_rgb[merge_rgb < 0] = merge_rgb[merge_rgb < 0] / denom * 127
        return merge_rgb.permute(1, 2, 0)

    white = torch.full((x, y, 3), background, requires_grad=False, dtype=torch.uint8, device=spike.device)
    c_pos_t = torch.tensor(c_pos, dtype=torch.uint8, device=spike.device)
    c_neg_t = torch.tensor(c_neg, dtype=torch.uint8, device=spike.device)
    if spike.shape[0] >= 2:
        pos_mask = spike[0] >= 1
        neg_mask = spike[1] >= 1
        if pos_mask.any():
            white[pos_mask] = c_pos_t
        if neg_mask.any():
            white[neg_mask] = c_neg_t
    else:
        mask = spike.sum(dim=0) >= 1
        if mask.any():
            white[mask] = c_neg_t
    return white


class EventCamera:
    """Simulated event-based camera (DVS-like) for RGB frames.

    Each pixel compares its log-intensity to a reference map; when the difference
    exceeds +/- threshold, a positive/negative event is emitted on the corresponding
    channel of the spike tensor (shape 2C x H x W, interleaved pos/neg).
    """

    def __init__(
        self,
        threshold: float = 0.0,
        input_resolution: tuple = (1, 128, 128),
        noise_level: float | None = None,
        multi_threshold: bool = False,
        device: str | None = None,
    ) -> None:
        """
        Args:
            threshold: minimum log-intensity variation required to trigger a spike.
            input_resolution: (c, h, w) of the input frames.
            noise_level: std of the additive gaussian noise on the input. None = no noise.
            multi_threshold: if True, spike amplitude = number of thresholds crossed
                (non-binary spike matrix). If False, spikes are binary (0/1).
            device: "cpu", "cuda" or None (= auto-detect).
        """
        self.resolution = input_resolution
        self.threshold = threshold
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False")
        self.device = device

        c, h, w = self.resolution
        self.grid_map = torch.zeros((c, h, w), requires_grad=False, device=device)
        self.spike = torch.zeros((2 * c, h, w), requires_grad=False, device=device)
        self.noise = noise_level
        self.multi_threshold = multi_threshold
        self.spike_mat_max = 0.0
        self._initialized = False

    def reset(self, img: torch.Tensor | None = None) -> None:
        """
        Reset the camera state (spike map, log reference, max spike amplitude).

        Args:
            img (torch.Tensor, optional): first frame of shape (c,h,w) used to initialize
                the log-intensity reference. When provided, the camera is marked as
                initialized and the next update() emits no spike, avoiding spurious
                events on the very first frame.
        """
        if img is not None:
            img = img.to(self.device).clamp_min(1e-10)
            self.grid_map = torch.log(img)
            self._initialized = True
        else:
            self.grid_map.zero_()
            self._initialized = False
        self.spike.zero_()
        self.spike_mat_max = 0.0

    def out(self) -> torch.Tensor:
        """Return the current spike map (2C x H x W, interleaved pos/neg channels)."""
        return self.spike

    def out_rgb(self, color: str = "blue", spike_frame: torch.Tensor | None = None) -> torch.Tensor:
        """Return the spike map rendered as an RGB image (H, W, 3)."""
        return self.convert_event_frame_to_RGB(color=color, spike_frame=spike_frame)

    def convert_event_frame_to_RGB(self, color: str = "blue", spike_frame: torch.Tensor | None = None) -> torch.Tensor:
        """
        Render an event frame to RGB (H, W, 3). Thin wrapper around render_spike().
        Args:
           color: "blue", "white" or "grad" (see render_spike).
           spike_frame: spike tensor to render; if None, uses the camera's current spike map.
        """
        spike = spike_frame if spike_frame is not None else self.spike
        return render_spike(spike, color=color, spike_mat_max=self.spike_mat_max)

    def update(self, img: torch.Tensor) -> None:
        """
        Update the camera state from one RGB frame of shape (c, h, w).
        The input tensor is NOT modified. The first frame only initializes the
        log-intensity reference and emits no spike (see reset()).
        """
        if not self._initialized:
            self.reset(img)
            return

        # add gaussian noise on img
        if self.noise is not None:
            tmp = torch.randn_like(img) * self.noise
            tmp[tmp < 3e-10] = 0
            img = img + tmp
        img = img.clamp_min(1e-10).to(self.device)  # copy: does not mutate the caller's tensor

        log_img = torch.log(img)
        diff = log_img - self.grid_map
        pos = diff > self.threshold
        neg = diff < -self.threshold

        # Vectorized over all channels at once: even spike channels = positive, odd = negative
        if self.multi_threshold:
            self.spike[0::2] = (diff * pos) // self.threshold
            self.spike[1::2] = (diff * neg) // -self.threshold
        else:
            self.spike[0::2] = pos.to(self.spike.dtype)
            self.spike[1::2] = neg.to(self.spike.dtype)

        self.grid_map[pos] = log_img[pos]
        self.grid_map[neg] = log_img[neg]

        spike_max = float(self.spike.max())
        if spike_max > self.spike_mat_max:
            self.spike_mat_max = spike_max


# Backward-compatible alias (former class name)
cam_evb = EventCamera
