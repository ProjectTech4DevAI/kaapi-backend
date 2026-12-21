# Cross-cutting: Exceptions & Error Handling

All paths relative to `backend/app/`.

## Global handlers
- `core/exception_handlers.py` — registered on the FastAPI app; maps exception types to HTTP responses. The `Exception` catch-all returns a fixed message, never `str(exc)`, so provider bodies and DB text don't reach callers. Unhandled `SQLAlchemyError` gets its own handler: a short generic message with 409 (unique violation, SQLSTATE 23505), 422 (foreign key 23503, or `DataError`), 503 (`OperationalError`) or 500 (any other); 4xx logs at warning, 5xx at error; SQL and parameters only go to logs.
- DB errors are classified only in `db_error_handler`: crud/services let `SQLAlchemyError` propagate (rollback, then `raise`), never catch `IntegrityError` to build a 409 or match error text. Clients get a short generic message per status; the SQLSTATE and constraint name go only to the log and the `db.constraint` Sentry tag. Sentry events carry `http.status_code`, `error.class` and `db.constraint` tags. Exceptions, each a client contract: eval `run_name` keeps its own 409 (`run_name_already_exists`), and collection rename maps its unique-index race to `CollectionNameConflictError` so the race and the pre-check return the same 409 message.
- `core/middleware.py` — request-level middleware. For a routed response with status >= 400 it reads the body and logs the client-facing error (the `error` field of an `APIResponse`, else raw text, max 1000 chars) as `response_error`. Handlers call `_mark_error_reported(request)` before they log a 5xx, so the middleware logs that 5xx at warning and does not report it again. A new handler that logs a 5xx at error must call it too, or each error becomes two Sentry issues. The `Exception` catch-all is the exception: Starlette runs it in `ServerErrorMiddleware`, outside this middleware, so `call_next` raises first and the middleware's `except` branch logs only at warning.

## Status-code selection
Raise `HTTPException` directly with the right status code from routes, crud, and service. Never raise a bare `ValueError` for a caller-facing failure: nothing catches it, so it becomes a 500 with a generic body.

| Condition | Code |
|---|---|
| Resource absent (ours, or one we reference upstream) | 404 |
| State conflict (already exists, already deleted) | 409 |
| Payload unparseable or wrong shape | 422 |
| Valid shape, unacceptable value | 400 |
| Upstream errored or unreachable (Langfuse, OpenAI, Gemini, KMS, object storage) | 502 |
| Our async infra could not accept the work (Celery broker) | 503 |
| Our bug (DB write failed, unexpected exception) | 500 |
| Caller over its rate limit (`core/rate_limit.py`, sets `Retry-After`) | 429 |

- A broad `except Exception` around a DB write must re-raise `HTTPException` first, otherwise a typed 4xx/5xx gets flattened to 500.

## Provider/SDK error convention
- `.claude/conventions/error-handling.md` — the standardized pattern for wrapping provider/SDK exceptions at service/crud call sites. Follow it for any new OpenAI/Gemini/Anthropic call site.

## Outbound retry policy
- `core/retry.py`: `is_transient(error)` (5xx or a connection that never reached upstream). Call sites use tenacity `@retry(stop=stop_after_attempt(4), retry=retry_if_exception(is_transient))` directly: `utils.send_callback`, `services/llm/jobs.py` and `services/llm/guardrails.py`. Batch providers keep their own policy.

## Route-level rules
- Routes return structured error codes + human-readable messages (see any module page's endpoint errors).
- Per-row/batch work isolates failures: one item's provider error must not fail sibling items (pattern used across evaluations and batch processing).
