# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Deprecated module path kept for backward compatibility.
# -----------------------------------------------------------------------------

"""Deprecated: import from `radiant_evb.camera` (installed package) or
`src.radiant_evb.camera` (from the repo root) instead."""

from .radiant_evb.camera import COLOR_MODES, EventCamera, cam_evb, render_spike

__all__ = ["EventCamera", "cam_evb", "render_spike", "COLOR_MODES"]
