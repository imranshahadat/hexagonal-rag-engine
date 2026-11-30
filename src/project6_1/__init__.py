"""Package entry point: run startup health checks for every dependency.

Imports are lazy (inside :func:`main`) so ``import project6_1`` stays
cheap and free of import cycles — the providers module pulls in every
adapter and the settings stack.
"""

from __future__ import annotations


def main() -> None:
    """Run the startup health checks and print one line per component."""
    import asyncio

    from .core.dependency.providers import run_startup_health_checks
    from .core.logging.setup import configure_logging

    configure_logging(json_renderer=False)
    statuses = asyncio.run(run_startup_health_checks())
    for component, status in sorted(statuses.items()):
        print(f"{component:>16}: {status}")


if __name__ == "__main__":
    main()
