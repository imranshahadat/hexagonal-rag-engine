# `.vscode/` — VS Code Workspace Settings

## Purpose
Configures VS Code to use the project's `uv`-managed virtual environment, strict-mode Pyright/Pylance type checking, and Ruff formatting on save. Can be regenerated at any time via `make vscode-settings`.

## File-by-File Breakdown

| File | Settings Configured | Role |
| :--- | :--- | :--- |
| `settings.json` | `python.defaultInterpreterPath` (`${workspaceFolder}/.venv/bin/python`), `python.analysis.typeCheckingMode` (`"strict"`), `editor.formatOnSave` (`true`), `[python].editor.defaultFormatter` (`"charliermarsh.ruff"`), `postman.settings.dotenv-detection-notification-visibility` (`false`) | Aligns editor diagnostics and formatting with `pyrightconfig.json` and `pyproject.toml`. |

## Connections & Data Flow
- **Upstream generators:** `Makefile` targets `vscode-settings` and `vscode` (note: running `make vscode-settings` overwrites `settings.json` with the 4 core Python/Ruff keys).
- **Related config:** `pyrightconfig.json`, `pyproject.toml` (`[tool.ruff]`, `[tool.pyright]`).

## How to Run
```bash
# Regenerate .vscode/settings.json
make vscode-settings

# Regenerate settings and open VS Code
make vscode
```
