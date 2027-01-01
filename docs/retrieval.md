# Retrieval

How `POST …/search` and `POST …/chat` turn a question into ranked chunks. [Architecture](architecture.md) covers the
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
| Lexical half         | `to_tsvector(pg_catalog.simple, content)` in the existing `tsv` column, ranked with `ts_rank_cd` | BM25 sparse vectors, computed by the Qdrant server               |
| Fusion               | Weighted sum of normalised scores, computed by `langchain_postgres`                              | Weighted reciprocal-rank fusion, `k = 60`, computed by the server |
| Extra infrastructure | None — vectors live beside the chunks                                                            | A separate service (`qdrant/qdrant:v1.20.3`)                      |
| Schema               | Table `chunk_embeddings` with a `vector(384)` column, HNSW and GIN indexes                       | Collection `chunk_embeddings` with named dense and sparse vectors |

The pgvector hybrid pass needs no extra migration: the `tsv` column and its GIN index already
exist. The language is `pg_catalog.simple` on purpose — the library default `english` stems
nothing useful for Arabic.

On Qdrant, each chunk and query is stemmed as Arabic or English, whichever most of its letters
belong to, and Arabic spelling variants (`أ`/`ا`, `ة`/`ه`, `ى`/`ي`, diacritics) are unified first.
Vectors built before this rule need a rebuild with mode `all`.

## Building vectors

`POST /api/v1/projects/{id}/embeddings` accepts an optional `mode`:

- `pending` (default) embeds only the chunks that have no vector yet. Reprocessing a document
  creates new chunk ids, so its chunks are embedded again.
- `all` embeds every chunk again. Use it after changing the embeddings model: `pending` cannot
  tell which model produced a stored vector.

The response reports `chunks` (embedded now) and `skipped` (already stored).

## Stale vectors

In pgvector, deleting a chunk deletes its vector through a database cascade. Qdrant has no such
link, so the app removes its vectors in two ways:

- **On delete:** once the transaction that deletes a document or project commits, its vectors are
  deleted from Qdrant. If Qdrant fails, the request still succeeds and the error is logged with
  the project id.
- **On build:** `POST /api/v1/projects/{id}/embeddings` removes every vector of the project that
  has no current chunk. This covers reprocessed documents and failed document cleanups. Vectors
  left by a failed project cleanup must be deleted from Qdrant by `project_id`.

## Project filter and the HNSW index

All projects share one HNSW index, and pgvector applies the project filter after the index scan.
A plain scan can therefore return fewer chunks than `limit`. Every connection sets
`hnsw.iterative_scan = strict_order` (pgvector 0.8 or later), so the scan continues until it has
enough chunks or reaches `hnsw.max_scan_tuples`. Small projects use an exact scan instead.

## Embedding dimensions

The first request that needs the vector store measures the model's output with one probe.
The app caches that size. `EMBEDDINGS_DIMENSION` is optional and only checks the result.

- **pgvector** checks the size against the fixed `vector(384)` column. Changing its width
  requires a migration and rebuilding the HNSW index.
- **Qdrant** creates `QDRANT_COLLECTION` at the measured size if it does not exist. An existing
  collection must have a named `dense` vector of that size. If it doesn't, choose a new
  collection name; the app never deletes or resizes the old collection.

After switching embedding models, restart the app and run `POST /api/v1/projects/{id}/embeddings`
with `{"mode": "all"}` for each project before searching, even if both models have the same
output size. You can reuse the existing chunks.

## Chat workflow

`POST …/chat` follows a fixed path (`services/workflow.py`):

1. **Plan:** the model turns the message and the earlier exchanges into a complete question and one search
   query, or two when the question needs two separate facts.
2. **Retrieve:** each query brings up to 20 chunks, filtered by the threshold below.
3. **Rerank:** if `RERANKER_MODEL` is set, a local cross-encoder orders the chunks of each query.
   The queries then take turns until `limit` excerpts are chosen.
4. **Answer:** the model names the excerpts it used, which become `sources`, then writes the answer. If the answer is missing, it writes one new query instead, and steps 2 to 4 run once
   more.

One message normally costs two model calls, and three with a second search; `usage` is their
total. If the plan is not valid JSON, the error is logged and the original message is searched.

The answer is plain text, because some providers, such as Groq, cannot stream a structured output.
Its first line is for the code: `SOURCES: 1, 3` before an answer, or `SEARCH: <query>` instead of
one. If the model leaves the line out, every chosen excerpt becomes a source.

### Streaming

`POST …/chat/stream` takes the same body as `…/chat` and sends server-sent events:

```text
data: {"type":"text","text":"Refunds are "}
data: {"type":"text","text":"accepted within 14 days."}
data: {"type":"done","exchange":{…}}
```

`exchange` is what `…/chat` returns in `data`, and it is already saved. An error before the first
text has the usual status and body; a later one is an event with `type`, `code` and `message`. A
model or a server that is down answers 503 with `ai_busy` (the provider's usage limit),
`ai_unavailable` (the chat model or the embeddings server) or `vector_store_unavailable`. If
the client leaves before `done`, the answer is not saved. `usage` can be `null` with an
OpenAI-compatible server that does not report tokens while streaming.

The answer is saved with its question and sources. To ask a follow-up, send the `conversation_id`
of the previous answer; the last 3 exchanges of that conversation are used:

```json
{ "message": "And how much is it?", "conversation_id": "…" }
```

A client can also choose the `id` of the question. Sending the same request again then returns the
saved answer instead of a second one. A question that fails is not saved.

The suggested reranker, `Xenova/ms-marco-MiniLM-L-6-v2`, is for English. `make eval` measures
search only, not the chat workflow.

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
| Nothing relevant   | Fixed "not enough information" answer                 |

Sources travel in a structured `sources` array instead of `[n]` markers in the text.

## Endpoint parameters

| Endpoint                            | Body                                                                |
| ----------------------------------- | ------------------------------------------------------------------- |
| `POST /api/v1/projects/{id}/search` | `query` (≤ 2000 chars), `limit` 1–50 (default 10), `mode` optional  |
| `POST /api/v1/projects/{id}/chat`   | `message` (≤ 2000 chars), `conversation_id` and `id` optional, `limit` 1–10 (default 5), `mode` optional |

## Measuring retrieval

`make eval` uploads `backend/evaluation/documents/` to a temporary project, asks the 28 questions of
`backend/evaluation/questions.json` in both modes and prints how often the right chunk is in the top 1, 5
and 10. It creates a throwaway account and deletes the project at the end. Run it before and after
every retrieval change. Results with `all-MiniLM-L6-v2` and chunks of 500 / 80 characters:

| Backend  | Mode   | hit@1 | hit@5 | hit@10 | MRR  |
| -------- | ------ | ----- | ----- | ------ | ---- |
| either   | dense  | 21%   | 46%   | 61%    | 0.32 |
| pgvector | hybrid | 32%   | 61%   | 71%    | 0.44 |
| qdrant   | hybrid | 46%   | 82%   | 89%    | 0.61 |

This model accepts 512 tokens, and it splits Arabic into many: chunks of 1000 Arabic characters
exceed the limit and the job fails. Keep `CHUNK_SIZE` near 500 for Arabic documents.

## Switching backends

```bash
make install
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
