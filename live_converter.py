# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

# -----------------------------------------------------------------------------
# Author:   Jonathan COURTOIS
# Email:    contact@jonathancourtois.com
# Description: Deprecated entry point - use `evb-live` or `python -m radiant_evb live ...`.
# -----------------------------------------------------------------------------

import warnings

try:
    from radiant_evb.cli_live import main
except ImportError:  # running from the repo without installing the package
    from src.radiant_evb.cli_live import main

if __name__ == "__main__":
    warnings.warn(
        "live_converter.py is deprecated; use `evb-live` or `python -m radiant_evb live ...`",
        DeprecationWarning,
        stacklevel=2,
    )
    main()
