# Module: Assistants, Conversations & Threads

OpenAI assistants, stored conversations and thread results. The Responses API integration was removed. No deep-dive doc yet.

All paths relative to `backend/app/`.

## Routes
- `api/routes/openai_conversation.py` — conversation management
- `api/routes/threads.py` — thread results
- `api/routes/assistants.py` — assistant CRUD

## Tables (SQLModel)
| Table | Model |
|---|---|
| `openai_conversation` (OpenAIConversation) | `models/openai_conversation.py` |
| `openai_thread` (OpenAIThread) | `models/threads.py` |
| `assistant` (Assistant) | `models/assistants.py` |

## Services / CRUD
- `crud/openai_conversation.py`, `crud/assistants.py`, `crud/thread_results.py`

## External
- OpenAI Assistants API, Langfuse tracing.
