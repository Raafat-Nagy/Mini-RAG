"""Measure retrieval on a fixed set of documents and questions.

Needs the API, a worker and their services (see docs/running.md). It uploads `documents/` to
a temporary project, asks every question in `questions.json` and deletes the project.
A hit is a chunk of the right file that contains the expected text.
"""

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).parent
LIMIT = 10
JOB_TIMEOUT_SECONDS = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--modes", nargs="+", default=["dense", "hybrid"])
    parser.add_argument("--details", action="store_true", help="list the misses")
    args = parser.parse_args()
    questions = json.loads((HERE / "questions.json").read_text())

    with httpx.Client(base_url=args.url, timeout=60) as api:
        log_in(api)
        name = f"evaluation-{uuid.uuid4().hex[:8]}"
        project = call(api, "POST", "/projects", json={"name": name})["id"]
        try:
            index(api, project, args.chunk_size, args.chunk_overlap)
            for mode in args.modes:
                report(mode, evaluate(api, project, questions, mode), args.details)
        finally:
            api.delete(f"/projects/{project}").raise_for_status()


def call(api: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    response = api.request(method, path, **kwargs)
    if response.is_error:
        raise SystemExit(f"{method} {path}: {response.status_code} {response.text}")
    return response.json()["data"]


def log_in(api: httpx.Client) -> None:
    """Use a new account, so the script never needs a real password."""
    account = {
        "email": f"evaluation-{uuid.uuid4().hex[:8]}@example.com",
        "password": uuid.uuid4().hex,
    }
    call(api, "POST", "/auth/register", json=account)
    token = call(api, "POST", "/auth/login", json=account)["access_token"]
    api.headers["Authorization"] = f"Bearer {token}"


def index(
    api: httpx.Client, project: str, size: int | None, overlap: int | None
) -> None:
    for path in sorted((HERE / "documents").iterdir()):
        call(
            api,
            "POST",
            "/documents/upload",
            data={"project_id": project},
            files={"file": (path.name, path.read_bytes(), "text/plain")},
        )
    options = {"chunk_size": size, "chunk_overlap": overlap}
    job = call(api, "POST", f"/projects/{project}/index", json=options)
    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
    while job["status"] not in {"done", "failed"}:
        if time.monotonic() > deadline:
            raise SystemExit("The job did not finish. Is `make worker` running?")
        time.sleep(0.5)
        job = call(api, "GET", f"/jobs/{job['id']}")
    if job["status"] == "failed":
        raise SystemExit(f"Indexing failed: {job['error_message']}")
    print(f"Indexed {job['result']['rag.embed']['chunks']} chunks.")


def evaluate(
    api: httpx.Client, project: str, questions: list[dict[str, str]], mode: str
) -> list[dict[str, Any]]:
    results = []
    for item in questions:
        body = {"query": item["question"], "limit": LIMIT, "mode": mode}
        started = time.monotonic()
        hits = call(api, "POST", f"/projects/{project}/search", json=body)["hits"]
        rank = next(
            (
                position
                for position, hit in enumerate(hits, start=1)
                if hit["filename"] == item["file"]
                and item["contains"].lower() in hit["content"].lower()
            ),
            None,
        )
        results.append({**item, "rank": rank, "seconds": time.monotonic() - started})
    return results


def report(mode: str, results: list[dict[str, Any]], details: bool) -> None:
    print(f"\n{mode:<16}{'n':>4}{'hit@1':>8}{'hit@5':>8}{'hit@10':>8}{'MRR':>7}")
    groups = ["all", *dict.fromkeys(item["type"] for item in results)]
    for group in groups:
        ranks = [item["rank"] for item in results if group in ("all", item["type"])]
        rates = [
            sum(rank is not None and rank <= top for rank in ranks) / len(ranks)
            for top in (1, 5, 10)
        ]
        mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
        cells = "".join(f"{rate:>8.0%}" for rate in rates)
        print(f"{group:<16}{len(ranks):>4}{cells}{mrr:>7.2f}")
    average = sum(item["seconds"] for item in results) / len(results)
    print(f"average search time: {average * 1000:.0f} ms")
    if details:
        for item in results:
            if item["rank"] is None or item["rank"] > 5:
                print(f"  {item['id']}: rank {item['rank']} - {item['question']}")


if __name__ == "__main__":
    main()
