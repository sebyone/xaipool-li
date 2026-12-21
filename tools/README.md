<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li tools

Command-line tools and helpers of the component.

| folder | what it is |
|---|---|
| [`check/`](check/) | list the models xpool-li can serve (calls `modelli_disponibili()`) |
| [`install/`](install/) | install & model-preparation, per hardware; the install scripts; the remote (vLLM) model servers. **Formerly `server/`.** |
| [`examples/`](examples/) | runnable usage examples (pool, in-process OpenAI, LLM client, catalog) with READMEs |

## `check` — list the served models

Shows the local models that xpool-li can serve (`nb`, `tox`, `yolo`, `vlm`) with
model, source, device and dependencies. It **calls `xaipool_li.modelli_disponibili()`**:
a single data source, no duplication of the catalog.

It lives in `tools/check/` — three files: the `check.py` script and two wrappers that
pick the right Python — `check.sh` (Linux/macOS/WSL) and `check.ps1`
(Windows/PowerShell). The wrappers look for a Python that has `xaipool_li` importable:
the **service venvs** that install the package editable (`aiasm/.venv`, `aiask/.venv`),
then the system Python. If none has it, they print how to obtain it and exit with
code 1.

```bash
tools/check/check.sh                      # the table, all stages
tools/check/check.sh --solo-caricabili    # only those installable on this machine
tools/check/check.sh --config app.json    # 'model' reflects the app's VLM_MODEL/TOX_MODEL/…
tools/check/check.sh --json               # JSON (for a script or a /health)
```

```powershell
powershell -ExecutionPolicy Bypass -File tools\check\check.ps1 [--json] [--solo-caricabili] [--config FILE]
```

- `--solo-caricabili` keeps only the stages whose Python dependencies are importable
  here (it only tries the `import`, it does **not** load the weights nor touch the
  GPU): "what would actually start".
- `--config FILE` reads a host app `config.json` and, where a key (`VLM_MODEL`, …) is
  set, shows the **configured** model instead of the default.

Running `check.py` by hand requires a Python with `xaipool_li` on the path (a
service's venv): the wrappers find it on their own.

The `*.config.*.json` files here are examples of host-app configuration, not of the
component (which stays agnostic toward whoever consumes it).
