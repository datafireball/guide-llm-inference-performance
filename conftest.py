"""Root conftest — makes `from bench.models import ...` work inside every
module's test_exercise.py.

Each module directory contains a `bench.py` SCRIPT (the module's benchmark
entry point). The tests prepend the module directory to sys.path to import
`exercise_*.py`, which means that script would shadow the top-level `bench/`
PACKAGE the fixtures need. Importing the package here, before any test module
loads, pins the correct `bench` in sys.modules so later imports hit the cache
instead of re-resolving through the shadowed path.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench          # noqa: E402,F401  — pin the package in sys.modules
import bench.models   # noqa: E402,F401
