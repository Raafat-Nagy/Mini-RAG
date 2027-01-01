# API

Every route, with an example from an empty account to an answer. The API also documents itself at
[localhost:8000/docs](http://localhost:8000/docs).

## Example

```bash
BASE=http://localhost:8000/api/v1

curl -X POST $BASE/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"me@example.com","password":"a-long-password"}'

TOKEN=$(curl -s -X POST $BASE/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"me@example.com","password":"a-long-password"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["access_token"])')

PROJECT=$(curl -s -X POST $BASE/projects -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"name":"Research"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["id"])')

curl -X POST $BASE/documents/upload -H "Authorization: Bearer $TOKEN" \
  -F "file=@./returns.txt" -F "project_id=$PROJECT"

JOB=$(curl -s -X POST $BASE/projects/$PROJECT/index -H "Authorization: Bearer $TOKEN" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["id"])')

curl $BASE/jobs/$JOB -H "Authorization: Bearer $TOKEN"   # repeat until "status": "done"

curl -X POST $BASE/projects/$PROJECT/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"message":"what is the refund window?","limit":5}'
```

```json
{
    "success": true,
    "message": "Answer generated.",
    "data": {
        "id": "…",
        "conversation_id": "…",
        "question": "what is the refund window?",
        "model": "openai/gpt-oss-120b",
        "answer": "Refunds are accepted within 14 days of delivery.",
        "sources": [
            {
                "chunk_id": "…",
                "document_id": "…",
                "filename": "returns.txt",
                "score": 0.61,
                "content": "Refunds are accepted within 14 days…"
            }
        ],
        "usage": { "input_tokens": 1240, "output_tokens": 12, "total_tokens": 1252 },
        "created_at": "…"
    }
}
```

Send the returned `conversation_id` with the next question to continue the conversation. To receive
the answer while it is written, use `…/chat/stream` ([events](retrieval.md#streaming)).

Search (`POST …/search`) returns the same hits without calling a chat model.

## Routes

The welcome and health routes live at `/` and `/health`, and `/health/ready` returns `503` when
PostgreSQL, Redis, the embeddings model or (when selected) Qdrant cannot be reached. The routes below are under
`/api/v1`. Project and document operations and `/auth/me` require the header
`Authorization: Bearer <token>`. Direct model routes are debug-only. Full request and
response schemas are in `/docs`.

| Group      | Main routes                                                                                           | Purpose                                     |
| ---------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Auth       | `POST /auth/register`, `POST /auth/login`, `GET /auth/me`                                             | Accounts and bearer tokens                  |
| Projects   | `GET/POST /projects`, `GET/PATCH/DELETE /projects/{id}`                                               | Project CRUD, scoped per owner              |
| Documents  | `POST /documents/upload`, `GET/DELETE /documents/{id}`, `GET /projects/{id}/documents`                | Upload and manage source files              |
| Processing | `POST /projects/{id}/documents/process`, `POST /documents/{id}/process`, `GET /documents/{id}/chunks`, `GET /processing/defaults` | Split documents and inspect chunks          |
| Retrieval  | `POST /projects/{id}/embeddings`, `POST /projects/{id}/search`                                        | Build vectors and search                    |
| Chat       | `POST /projects/{id}/chat`, `POST /projects/{id}/chat/stream`, `GET /projects/{id}/conversations`, `GET /conversations/{id}/exchanges`, `PATCH/DELETE /conversations/{id}` | Grounded answers and saved conversations |
| Jobs       | `POST /projects/{id}/index`, `GET /jobs/{id}`, `GET /projects/{id}/jobs/latest`                       | Process and embed in one job, follow it     |
| Debug      | `POST /chat`, `POST /chat/stream`, `POST /embeddings`                                                 | Direct model access for a signed-in user, only when `DEBUG=true` |
