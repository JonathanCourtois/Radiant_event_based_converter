# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Deprecated entry point - use `evb-probe` or `python -m radiant_evb probe ...`.
# -----------------------------------------------------------------------------

import warnings

try:
    from radiant_evb.probe import main
except ImportError:  # running from the repo without installing the package
    from src.radiant_evb.probe import main

if __name__ == "__main__":
    warnings.warn(
        "list_cameras_probe.py is deprecated; use `evb-probe` or `python -m radiant_evb probe ...`",
        DeprecationWarning,
        stacklevel=2,
    )
    main()
