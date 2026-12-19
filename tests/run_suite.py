"""Reliable test runner — reports the true process exit code.

Runs every tests/test_*.py file, collects per-test results, and exits with
a nonzero status if ANY test fails. Subprocess wrappers that swallow child
failures are deliberately avoided; this script itself propagates failure
via sys.exit(1).
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "webapp"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

passes: list[str] = []
failures: list[tuple[str, str, str]] = []

for test_file in sorted(glob.glob(str(ROOT / "tests" / "test_*.py"))):
    name = os.path.basename(test_file)
    spec = importlib.util.spec_from_file_location(name[:-3], test_file)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        failures.append((name, "MODULE-LOAD", f"{type(e).__name__}: {e}"))
        continue
    for attr in sorted(dir(mod)):
        if not attr.startswith("test_"):
            continue
        fn = getattr(mod, attr)
        if not callable(fn):
            continue
        try:
            fn()
            passes.append(f"{name}::{attr}")
        except Exception as e:
            failures.append((name, attr, f"{type(e).__name__}: {e}"))

print("=" * 70)
print(f"PASSED: {len(passes)}")
for p in passes:
    print(f"  PASS {p}")
print(f"FAILED: {len(failures)}")
for name, attr, err in failures:
    print(f"  FAIL {name}::{attr} — {err}")
print("=" * 70)
print(f"TOTAL: {len(passes)} passed, {len(failures)} failed")

# Exit with a REAL failure code so callers / CI see the true result.
sys.exit(1 if failures else 0)
