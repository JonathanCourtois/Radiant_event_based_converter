# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Jonathan Courtois

"""Dispatcher for `python -m radiant_evb <convert|live|probe> [options]`."""

import sys


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print("usage: python -m radiant_evb <convert|live|probe> [options]")
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "convert":
        from .cli_convert import main as cmd_main
    elif cmd == "live":
        from .cli_live import main as cmd_main
    elif cmd == "probe":
        from .probe import main as cmd_main
    else:
        print(f"unknown command: {cmd!r}\nusage: python -m radiant_evb <convert|live|probe> [options]")
        return 2
    cmd_main(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
