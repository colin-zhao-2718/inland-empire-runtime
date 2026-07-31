"""
Inland Empire — Disco Elysium cognitive agent runtime.

Entry point.  For the CLI use ``ie`` (installed via the pyproject.toml
``[project.scripts]`` entry point), or run directly::

    python -m inland_empire.cli observe "some text"
"""

from inland_empire.cli import main

if __name__ == "__main__":
    main()
