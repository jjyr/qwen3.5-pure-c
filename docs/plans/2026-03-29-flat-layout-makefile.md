# Flat Layout And Makefile Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Flatten all production `.c`/`.h` files to the repository top level and replace the CMake build with a handwritten `Makefile`.

**Architecture:** Treat this as a structural refactor, not a behavior change. First lock the requirement with a failing regression test for top-level file layout and `Makefile` presence. Then move every production source/header file to the repository root, rewrite all include paths and build references, and finally replace `CMakeLists.txt` usage with a handwritten `Makefile` that builds the library, CLI, and unit tests on macOS.

**Tech Stack:** `C17`, handwritten `Makefile`, Apple `clang`/`clang++`, `ar`, Apple `Accelerate`, thin Objective-C++ `Metal` bridge, `pytest`.

---

### Task 1: Lock The New Layout With A Failing Test

**Files:**
- Create: `tests/python/test_layout_makefile.py`

**Step 1: Write the failing test**

```python
from pathlib import Path


def test_flat_top_level_layout_and_makefile():
    assert Path("Makefile").exists()
    assert not list(Path("src").rglob("*.c"))
    assert not list(Path("src").rglob("*.h"))
    assert not list(Path("include").rglob("*.h"))
    for name in [
        "qw35.c",
        "backend_ref.c",
        "backend_accelerate.c",
        "backend_metal.mm",
        "model.c",
        "session.c",
        "qw35.h",
        "model.h",
        "session.h",
    ]:
        assert Path(name).exists(), name
```

**Step 2: Run test to verify it fails**

Run: `PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/py python3 -m pytest tests/python/test_layout_makefile.py -q`
Expected: FAIL because `Makefile` is missing and sources/headers still live under subdirectories.

**Step 3: Commit**

```bash
git add tests/python/test_layout_makefile.py
git commit -m "test: lock flat layout and makefile requirement"
```

### Task 2: Flatten Production Source And Header Files

**Files:**
- Move: `include/qw35/*.h` -> `./*.h`
- Move: `src/**/*.c` -> `./*.c`
- Move: `src/backend/backend_metal.mm` -> `./backend_metal.mm`
- Modify: every production/test file that includes `qw35/...`
- Modify: `README.md`
- Modify: `docs/architecture.md`
- Modify: `docs/specs/qw35-pack-format.md`

**Step 1: Run the failing test again**

Run: `PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/py python3 -m pytest tests/python/test_layout_makefile.py -q`
Expected: still FAIL.

**Step 2: Move files and rewrite include paths**

Rules:
- production `.c`, `.h`, and `.mm` files must live at repo top level
- replace `#include "qw35/foo.h"` with `#include "foo.h"`
- remove stale `src/`/`include/qw35/` references from docs that describe current layout
- keep tests under `tests/`

**Step 3: Run the layout test**

Run: `PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/py python3 -m pytest tests/python/test_layout_makefile.py -q`
Expected: still FAIL only because `Makefile` is not implemented yet.

**Step 4: Commit**

```bash
git add README.md docs/architecture.md docs/specs/qw35-pack-format.md *.c *.h *.mm tests/python/test_layout_makefile.py tests/unit
git commit -m "refactor: flatten source and header layout"
```

### Task 3: Replace CMake With A Handwritten Makefile

**Files:**
- Create: `Makefile`
- Remove or stop relying on: `CMakeLists.txt`
- Modify: `tests/python/test_cli_smoke.py`
- Modify: `tests/python/test_e2e_parity.py`
- Modify: `tests/python/test_perf_smoke.py`
- Modify: `README.md`

**Step 1: Extend the test surface to hit the Makefile**

Add a smoke test:

```python
import subprocess


def test_makefile_help():
    result = subprocess.run(
        ["make", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "test" in result.stdout
```

**Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/py python3 -m pytest tests/python/test_layout_makefile.py -q`
Expected: FAIL because `Makefile` does not exist or does not support `help`.

**Step 3: Write the Makefile**

Requirements:
- build `libqw35.a`
- build `qw35_cli`
- build all unit tests
- support Apple `Accelerate`
- support optional `Metal`
- provide `all`, `clean`, `test-unit`, `test-python`, and `test` targets
- compile against top-level headers with `-I.`

**Step 4: Update Python smoke tests**

Rules:
- stop depending on `./build/...`
- use Makefile outputs consistently
- keep the existing CLI/runtime expectations intact

**Step 5: Run tests to verify they pass**

Run: `make clean && make test`
Expected: PASS.

**Step 6: Commit**

```bash
git add Makefile README.md tests/python/test_cli_smoke.py tests/python/test_e2e_parity.py tests/python/test_layout_makefile.py tests/python/test_perf_smoke.py
git commit -m "build: replace cmake with handwritten makefile"
```

### Task 4: Final Verification And Cleanup

**Files:**
- Remove: `CMakeLists.txt` if it is no longer part of the supported workflow
- Remove: stale generated assumptions from docs if needed

**Step 1: Run full verification**

Run: `make clean && make test`
Expected: PASS.

**Step 2: Check git state**

Run: `git status --short`
Expected: clean worktree.

**Step 3: Commit final cleanup if needed**

```bash
git add -A
git commit -m "chore: remove stale cmake build entrypoint"
```
