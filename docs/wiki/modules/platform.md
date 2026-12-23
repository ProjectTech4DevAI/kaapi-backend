# Module: Platform (misc shared surfaces)

Small shared surfaces that don't warrant their own page.

All paths relative to `backend/app/`.

| Surface | Routes | Tables / Models | Logic |
|---|---|---|---|
| Analytics | `api/routes/analytics.py` | `models/analytics.py` | `services/analytics/` |
| Notifications | — | `notification` (`models/notification.py`) | `services/notifications/`, `crud/notification.py` |
| Feature flags | `api/routes/features.py` | `feature_flag` (`models/feature_flag.py`) | `core/feature_flags/`, `crud/feature_flag.py` |
| Languages | `api/routes/languages.py` | `global.languages` (`models/language.py`) | `crud/language.py` |
| Credentials | `api/routes/credentials.py` | `credential` (`models/credentials.py`) | `crud/credentials.py`; provider keys per org/project; envelope encryption (KMS-wrapped data key + AES-GCM), prefix-versioned ciphertexts |
| Model config | `api/routes/model_config.py` | `model_config` (`models/model_config.py`) | `crud/model_config.py`; cost: `estimate_model_cost` (single lookup) vs `list_model_pricing` + `compute_cost_from_pricing` (one batched lookup — use in loops/aggregations, e.g. `services/analytics/aggregation.py`) |
| Bucket providers | — | reuses `credential` (`google-gcp`) | `services/buckets/` — global registry + resolver (`providers/`), GCS V4 signed + bulk-signed URLs with a 24h expiry cap (`providers/gcs.py`, cap in `providers/base.py`), attachment path selection + URL resolution (`attachments.py`) |
| Webhook log | — (write-only, no reader yet) | `webhook_log` (`models/webhook_log.py`) | `crud/webhook_log.py`; one row per `send_callback` (`utils.py`) call: DELIVERED / FAILED / REJECTED (SSRF-validation failure, no request), attempt count, last status code, `latency` (ms, all attempts incl. backoff), `request_bytes`, client `request_metadata` (payload itself not stored), truncated response, `trace_id` = correlation id. Attribution via `send_callback` kw-only `resource_type` / `resource_id` / `project_id` / `organization_id` / `request_metadata`; write failures are logged and swallowed |
| Cron | `api/routes/cron.py` | — | triggers batch polling (`crud/evaluations/cron.py`, `crud/assessment/cron.py` — the latter polls `method == RUN` assessments only; API-client BATCH runs are driven by their own Celery self-re-enqueue); `llm_call` retention redaction (`services/llm/retention.py`, see [llm-call.md](llm-call.md)) |
| Jobs | — | `job` (`models/job.py`), `batch_job` (`models/batch_job.py`) | `crud/jobs.py`, `crud/job/`, `services/job_monitoring.py` |
| Redis cache | — | — | `core/cache.py` — `get_or_set_json(key, ttl, load)` (cache-aside; a failed or timed-out read (`CACHE_REDIS_TIMEOUT_SECONDS`) returns `load()` without writing; a miss or unreadable entry calls `load()` and writes the key) and `delete(*keys)`; Redis failures are logged, never raised. Callers own key shape and tenant scoping (put `project_id` in the key). Used for assessment config blobs (`crud/assessment/api.py::read_assessment_blob`) |

## Credential contracts

`models/provider_credentials.py` holds the `Provider` enum, one Pydantic model
per provider (`OpenAICredentials`, `LangfuseCredentials`, `GoogleCredentials`, …),
the `ProviderCredentials` union and `ProviderConfig`. `core/providers.py` holds
the logic: `PROVIDER_CONFIGS` maps each provider to its model plus its sensitive
(masked) fields, and `validate_provider` / `parse_provider_credentials` /
`mask_credential_fields` use it. Those models are the
single source of truth:

- `ProviderConfig.required_fields` is derived from the model, so a schema change
  and the validation gate can't drift apart.
- Request models (`CredsCreate.credential`, `CredsUpdate.credential`,
  `OnboardingRequest.credentials`) are keyed by `Provider` and typed as the union
  of those models, so the shape lands in the OpenAPI schema instead of
  `dict[str, Any]` — adding or changing a required field is a visible contract
  change.
- Payloads allow extra keys (callers store provider knobs beyond the declared
  auth fields); they round-trip via `model_dump(exclude_unset=True)`. A model
  declares the fields Kaapi itself requires — `google` routes to Google AI
  Studio (`LLMProvider._registry`), so it declares `api_key` only.
- `GoogleGcpCredentials.sa_key` is `dict[str, JsonValue]`, so a stringified
  JSON key is rejected at create/update. Rows saved before this as a string
  must be re-saved as an object.
- `GoogleGcpCredentials.sa_key` is required; `project_id` is optional and
  defaults to the key's own. `location` must match `GCP_LOCATION_PATTERN` (a bare region name); a blank one is stored as `global`.
- Responses (`CredsPublic.credential`, `GET /credentials/provider/{provider}`)
  are masked, so they are typed `CredentialPayload` (`dict[str, JsonValue]`)
  rather than a provider model.

Adding a provider = add the enum member, the model, and its `PROVIDER_CONFIGS`
entry; nothing else needs to know.

## Model config catalog

`global.model_config` rows are seeded by migrations (052 OpenAI, 063 STT/TTS,
066 `google-aistudio` copies, 090 current-generation OpenAI + Anthropic).
`GET /models/providers` lists only providers that have an active row, so a
provider with no rows is invisible to the config UI.

090 upserts its rows, so an existing row is repaired rather than skipped.

A `config.effort` key marks a reasoning model (`is_reasoning_model`): the OpenAI
mapper routes `effort` into `reasoning`, and config-version updates strip
`temperature`. For OpenAI, a missing or inactive model row is rejected (400,
pointing at `DEFAULT_TEXT_MODELS["openai"]`) at config/version save, inline
`/llm/call`, and stored-config resolution (`crud/model_config.py:_validate_model_or_raise`).
Other providers only log a warning, and the model then gets no effort handling
and no cost estimate (`pricing` NULL also means no estimate).
