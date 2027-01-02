---
name: commit
description: >-
  Pre-commit audit, C++ formatting, hygiene cleanup, build/test verification, documentation sync,
  and scoped commit creation for benzene. Use when the user asks to clean up, review formatting/style,
  verify consistency, or commit changes in this repository.
---

# Pre-Commit Audit, Hygiene & Scoped Commit

Complete the hygiene criteria in [docs/dsp-template-library.md §7](../../../docs/dsp-template-library.md#7-programming-guidelines-and-conventions) and [docs/dsp-optimization-guide.md §7.2](../../../docs/dsp-optimization-guide.md#72-final-hygiene-and-sign-off-checklist) before committing. Never run `git push` unless explicitly requested.

## 1. Hygiene, Comment & Dead-Code Audit

Review `git status -s` and `git diff`:
- Strip ASCII banner dividers (`// ---`), exclamation marks, narrative/history comments, and redundant inline comments; keep only brief factual notes matching existing files under `benzene/dsp/models/`.
- Verify Python docstrings match current blobs/recipes, and purge unreferenced C++ constants/helpers/headers and unused Python imports (AST check).
- Confirm layer boundaries, anonymous `namespace { ... }` isolation, and clean removal of temporary files/backups locally and on VENTUNO Q.

## 2. Format Modified/Added C++ Files

```bash
bash -c 'set -euo pipefail; source scripts/_common.sh
HOST_WS="${LOCAL_WORKSPACE_FOLDER:-$WS}"
docker run --rm --platform linux/amd64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,source=$HOST_WS,target=$WS" -w "$WS/benzene" "$SNAPDRAGON_TOOLCHAIN_IMAGE" \
  bash -c "\$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-clang-format -i <relative_cpp_files...>"'
```

Check `git diff` to ensure zero formatting churn in untouched code.

## 3. Build, Unit Tests & Verification

1. If any C++/IDL/CMake file changed: `./benzene/build.sh` (with `BENZENE_MEASUREMENT=OFF`).
2. If any Python file changed:
   ```bash
   python3 -m py_compile <modified_py_files...>
   PYTHONPATH=$PWD/benzene/python /opt/torch/venv-models/bin/python -m unittest discover -s benzene/python/tests -v
   ```
3. If DSP/host code changed after the last device run: deploy via `board.push_build()` and verify bit-exact parity (and peer-model regression when shared headers changed).

## 4. Documentation Sync

Update docs only at their existing granularity (no implementation minutiae):
- [README.md](../../../README.md) — new/updated model benchmark rows and `Evaluation & Verification` commands.
- [docs/dsp-template-library.md](../../../docs/dsp-template-library.md) — new shared `vector/` / `tile/` / `primitives/` / `kernels/` APIs.
- Leave [docs/dsp-performance-notes.md](../../../docs/dsp-performance-notes.md) untouched unless explicitly updating the empirical paper.

## 5. Scoped Commit Creation

Match `git log -n 10 --oneline` by splitting multi-area diffs into clean, concern-scoped commits (`docs:`, `dsp, python:`, `dsp, host, python:`), then confirm `git status -s` is clean.
