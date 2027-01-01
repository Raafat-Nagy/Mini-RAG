import ast
from pathlib import Path

VERSIONS_DIR = Path(__file__).resolve().parents[2] / "alembic" / "versions"


def _revisions() -> dict[str, str | None]:
    revisions: dict[str, str | None] = {}
    for path in VERSIONS_DIR.glob("*.py"):
        values: dict[str, object] = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in {"revision", "down_revision"}:
                    values[node.target.id] = ast.literal_eval(node.value)
        revisions[str(values["revision"])] = values["down_revision"]

    return revisions


def test_migrations_form_a_single_chain_with_one_head() -> None:
    revisions = _revisions()
    parents = {parent for parent in revisions.values() if parent is not None}
    heads = sorted(set(revisions) - parents)

    assert heads == ["0005_conversations"]

    chain = [heads[0]]
    while (parent := revisions[chain[-1]]) is not None:
        chain.append(parent)

    assert chain[::-1] == [
        "0001_initial_schema",
        "0002_latest_processing_result",
        "0003_pgvector_embeddings",
        "0004_jobs",
        "0005_conversations",
    ]
