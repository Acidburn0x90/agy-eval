"""Entry point for `python -m agy_eval`."""
from __future__ import annotations

import sys


def _main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "admit":
        from agy_eval.admit import main_admit

        return main_admit(argv[1:])

    if (
        argv
        and argv[0] == "regression"
        and "--no-log" in argv[1:]
        and not any(a == "--ablate" or a.startswith("--ablate=") for a in argv[1:])
    ):
        from agy_eval.regression_core import main_regression

        return main_regression(argv[1:])

    from agy_eval.cli import main

    return main(argv)


if __name__ == "__main__":
    raise SystemExit(_main())
