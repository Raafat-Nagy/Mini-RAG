"""Keep the boundaries of the modular monolith."""

import ast
from collections.abc import Iterator
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "src" / "app"
MODULES = APP / "modules"


def _imports(root: Path) -> Iterator[tuple[Path, str]]:
    """Yield every (file, imported app module) pair below a directory."""
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.startswith("app."):
                    yield path.relative_to(APP), name


def test_modules_reach_each_other_only_through_public_interfaces() -> None:
    offenders = []
    for path, name in _imports(MODULES):
        parts = name.split(".")
        if len(path.parts) < 3 or parts[1] != "modules" or parts[2] == path.parts[1]:
            continue
        is_model = "models" in path.with_suffix("").parts
        is_router = {"router", "routers"} & set(path.with_suffix("").parts)
        allowed = (
            parts[3:] == ["public"]
            # Relationships between tables, and FastAPI dependencies of HTTP handlers.
            or (is_model and parts[3] == "models")
            or (is_router and parts[3:] == ["deps"])
        )
        if not allowed:
            offenders.append(f"{path} -> {name}")
    assert offenders == []


def test_jobs_do_not_know_the_work_they_track() -> None:
    known = {
        name.split(".")[2]
        for _, name in _imports(MODULES / "jobs")
        if name.startswith("app.modules.")
    }
    assert known == {"jobs", "projects", "auth"}


def test_the_queue_only_delivers() -> None:
    assert not [name for _, name in _imports(APP / "queue") if "modules" in name]
