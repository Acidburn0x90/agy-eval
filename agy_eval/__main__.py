"""Entry point for `python -m agy_eval`."""
from __future__ import annotations

import sys

from agy_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
