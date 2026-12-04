# `src/` — Application Source Root

## Purpose
Top-level `src`-layout directory required by `pyproject.toml` (`[build-system]` using `uv_build`). It isolates the installable Python package (`project6_1`) from repository-level tooling (`scripts/`, `deep_evals_matric/`, `tests/`, `golden_dataset/`).

## Subdirectories
| Directory | Responsibility | Documentation |
| :--- | :--- | :--- |
| `src/project6_1/` | Complete application package: configuration, DI, exceptions, logging, resilience, security, domain ports, infrastructure adapters, and real-pipeline evaluation agent. | [`project6_1/ARCHITECTURE.md`](./project6_1/ARCHITECTURE.md) |

## Connections & Data Flow
- **Upstream callers:** Installed editable into `.venv` via `uv sync` (`pyproject.toml` `[tool.uv] package = true`). Standalone scripts under `scripts/` and `deep_evals_matric/bootstrap.py` also prepend `src/` to `sys.path` when invoked directly.
- **Downstream targets:** Everything inside `src/project6_1/`.
- **Static analysis scope:** Included in both `pyrightconfig.json` (`"include": ["src", "tests"]`) and `pyproject.toml` (`[tool.ruff] src = ["src", "injection", "examples"]`).

## How to Run
```bash
# Run package startup health checks
uv run python -m project6_1
uv run project6-1

# Lint & strict type check all source modules
uv run ruff check src
uv run pyright src
```
