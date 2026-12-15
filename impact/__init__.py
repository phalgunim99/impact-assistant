"""Requirement change-impact assistant."""
import sys

if sys.version_info < (3, 11):
    raise SystemExit(
        "This project needs Python 3.11 or newer, but this is Python "
        f"{sys.version_info[0]}.{sys.version_info[1]}. See 'Run it' in README.md."
    )
