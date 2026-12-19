"""Module entrypoint for `python -m lightening_fdtd`."""

from __future__ import annotations

from lightening_fdtd.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
