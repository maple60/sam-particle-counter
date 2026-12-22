"""Kept so that ``uv run main.py`` keeps working.

The launcher now lives in the package: ``uv run sam-particle-counter``
does the same thing.
"""

from sam_particle_counter.__main__ import main

if __name__ == "__main__":
    main()
