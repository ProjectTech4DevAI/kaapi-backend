# Module: Assistants

OpenAI assistant CRUD. The Responses API, OpenAI conversations and Threads were removed (`openai_conversation` and `openai_thread` are dropped in migrations 095 and 098). No deep-dive doc yet.

All paths relative to `backend/app/`.

## Routes
- `api/routes/assistants.py` — assistant CRUD (tagged deprecated in OpenAPI)

## Tables (SQLModel)
| Table | Model |
|---|---|
| `assistant` (Assistant) | `models/assistants.py` |

## Services / CRUD
- `crud/assistants.py`

## External
- OpenAI Assistants API.
