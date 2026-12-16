# Module: Assistants & Threads

OpenAI assistants and thread results. The Responses API and OpenAI conversations were removed (`openai_conversation` is dropped in migration 095). No deep-dive doc yet.

All paths relative to `backend/app/`.

## Routes
- `api/routes/threads.py` — thread results
- `api/routes/assistants.py` — assistant CRUD

## Tables (SQLModel)
| Table | Model |
|---|---|
| `openai_thread` (OpenAIThread) | `models/threads.py` |
| `assistant` (Assistant) | `models/assistants.py` |

## Services / CRUD
- `crud/assistants.py`, `crud/thread_results.py`

## External
- OpenAI Assistants API, Langfuse tracing.
