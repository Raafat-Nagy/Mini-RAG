# Observability

Two ways to see what happened: **logs** for every request and job, and **traces** for the steps
behind each answer.

## Logs

The API and the worker write one format to their terminals:

```text
time level [id] logger: message
```

- In the API, `id` is the request. Every response returns it in the `X-Request-ID` header, and each
  request ends with a line that has its method, path, status and time. A streamed answer is timed to
  its end. Successful health checks are not logged.
- In the worker, `id` is the job. Each step logs its time, or its error.

To follow a job from the API to the worker, find the line `Job … was sent to the queue` of the
request, then search the worker's output for that job id.

Logs do not hold the text of questions or documents. Keep it that way in new log lines.

## Traces in LangSmith

A trace shows one answer step by step (plan, retrieve, rerank, answer): the time, the prompts, the
excerpts with their scores, and the tokens. Use it to find out which step made an answer wrong or
slow.

1. Create an account at [smith.langchain.com](https://smith.langchain.com) and an API key in its
   settings.
2. Set `LANGSMITH_API_KEY` in `backend/.env`. An account outside the US region also needs
   `LANGSMITH_ENDPOINT`.
3. Restart `make run`, ask a question, and open the project `mini-rag` (`LANGSMITH_PROJECT`).

Each trace carries the `request_id` and the `project_id` in its metadata, so a request in the logs
can be found in LangSmith.

**What leaves the machine:** the question, the last messages of the conversation, the excerpts and the
answer. The user's email and id are not added. Remove the key to stop sending.

Without a key nothing is sent, even if the machine has its own `LANGSMITH_TRACING` variable. Traces
are sent in the background, so chat keeps working when LangSmith does not answer.

## Where the code lives

| File                                       | Role                                                   |
| ------------------------------------------ | ------------------------------------------------------ |
| `backend/src/app/observability/logs.py`    | The format, the current id, and the line of each request |
| `backend/src/app/observability/tracing.py` | Turns LangSmith on while the API runs                  |

LangGraph reports its steps by itself, so a new step in the chat workflow appears without more code.
