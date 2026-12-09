# Retrieval

How `POST …/search` and `POST …/chat` turn a question into ranked chunks. The README covers the
pipeline; this page covers the behaviour that differs between modes and backends.

## Modes

Both endpoints accept `"mode": "dense" | "hybrid"`. Omitting it uses `SEARCH_MODE`, so the
deployment default applies without any client change.

| Mode     | What runs                                                                          | Scores                                                        |
| -------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `dense`  | One embedding of the query, cosine search over the project's vectors               | `1 - distance`, clamped to 0..1                               |
| `hybrid` | Dense pass + full-text pass, each returning `HYBRID_CANDIDATES` chunks, then fused | Relative ranks, scaled so the best hit of the response is 1.0 |

`HYBRID_DENSE_WEIGHT` (0..1, default `0.5`) balances the halves: `0` is lexical only, `1` is
dense only. A request can override the store's balance; omitting it keeps the configured value.

## Backend differences

Both backends implement the same contract but fuse differently, so equal weights do not
guarantee identical ordering.

| Aspect               | pgvector                                                                                         | Qdrant                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| Lexical half         | `to_tsvector(pg_catalog.simple, content)` in the existing `tsv` column, ranked with `ts_rank_cd` | BM25 sparse vectors (`Qdrant/bm25`)                               |
| Fusion               | Weighted sum of normalised scores, computed by `langchain_postgres`                              | Weighted reciprocal-rank fusion, `k = 60`, computed by the server |
| Extra infrastructure | None — vectors live beside the chunks                                                            | A separate service (`qdrant/qdrant:v1.20.3`)                      |
| Schema               | Table `chunk_embeddings` with a `vector(384)` column, HNSW and GIN indexes                       | Collection `chunk_embeddings` with named dense and sparse vectors |

The pgvector hybrid pass needs no extra migration: the `tsv` column and its GIN index already
exist. The language is `pg_catalog.simple` on purpose — the library default `english` stems
nothing useful for Arabic.

## Grounded chat threshold

`MIN_SCORE = 0.2` is calibrated on cosine similarity, so chat never applies it to a fused rank.
With `mode = hybrid` the fused ranking only picks the candidates; those chunks are re-scored
densely (one extra embedding call) and the cosine values decide what reaches the prompt.

| Rule               | Value                                                |
| ------------------ | ---------------------------------------------------- |
| Minimum similarity | `0.2` on cosine                                      |
| Excerpts           | `limit`, default 5, max 10                           |
| Per-excerpt cap    | 1200 characters                                      |
| Total context cap  | 6000 characters                                      |
| Nothing relevant   | Fixed "not enough information" answer, no model call |

Sources travel in a structured `sources` array instead of `[n]` markers in the text.

## Endpoint parameters

| Endpoint                            | Body                                                                |
| ----------------------------------- | ------------------------------------------------------------------- |
| `POST /api/v1/projects/{id}/search` | `query` (≤ 2000 chars), `limit` 1–50 (default 10), `mode` optional  |
| `POST /api/v1/projects/{id}/chat`   | `message` (≤ 2000 chars), `limit` 1–10 (default 5), `mode` optional |

## Switching backends

```bash
uv sync --extra qdrant
make qdrant-up
```

```env
VECTOR_STORE_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_API_KEY=the-same-token-you-gave-the-container
```

`QDRANT_API_KEY` is sent to the container as `QDRANT__SERVICE__API_KEY`, so one value secures
both sides; leave it empty only while the port stays bound to localhost. Vectors are not
migrated between backends: after switching, run `POST /api/v1/projects/{project_id}/embeddings`
again for each project.
