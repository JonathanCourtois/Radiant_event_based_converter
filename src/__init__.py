# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Backward-compatible shim. The code now lives in the `radiant_evb` package.
# -----------------------------------------------------------------------------

"""Backward-compatible `src` package: re-exports the `radiant_evb` public API."""

from .radiant_evb import COLOR_MODES, EventCamera, cam_evb, render_spike

__all__ = ["EventCamera", "cam_evb", "render_spike", "COLOR_MODES"]
__version__ = "2.1.0"
