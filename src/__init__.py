# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Radiant EVB - event-based camera converter for RGB video.
# -----------------------------------------------------------------------------

"""Radiant EVB: event-based camera model and converters for RGB video."""

from .camera_eventbased import COLOR_MODES, EventCamera, cam_evb, render_spike

__all__ = ["EventCamera", "cam_evb", "render_spike", "COLOR_MODES"]
__version__ = "2.0.0"
