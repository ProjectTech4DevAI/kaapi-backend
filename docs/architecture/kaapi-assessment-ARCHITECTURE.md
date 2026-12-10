# Kaapi Assessments: Architecture Overview

## 1. Purpose

An **assessment** grades submissions with an LLM and returns one structured result
per submission. A *submission* is one item to judge: an essay, a scanned answer
sheet, a photo, a recording.

The module is domain-agnostic. The caller describes everything in a saved config:
the columns a submission has, the rubric, the exact JSON shape of the output, and
which provider and model do the work. A fixed output shape means results can be
summed, ranked, filtered or sent back to the submitter as feedback, without
parsing free text.

A run is a pipeline of up to two kinds of stage. **Both are optional, but a config
must declare at least one:**

- **Pre-filter** (e.g. `topic_relevance`): a cheap LLM check such as "is this
  submission on-topic?". It returns a verdict and can stop a submission from
  reaching the grading stage.
- **Assessment**: the grading call that applies the rubric and returns the
  structured result.

Any mix works: pre-filter only (screen or classify), assessment only (grade
everything), or both (screen first, then grade what passed). See §7.

---

## 2. Methods

`POST /assessments` serves two methods. The shape of `input.data` picks one; there
is no mode flag.

| Method | Description |
|---|---|
| **RESPONSE** | &bull; One submission per request<br>&bull; `input.data` is a single row object<br>&bull; Direct provider calls, all stages in one Celery task<br>&bull; Use it when you need a fast answer for a single item<br>&bull; `callback_url` is required<br>&bull; Result arrives on the webhook only |
| **BATCH** | &bull; Many submissions per request<br>&bull; `input.data` is a list of rows, or `input.submission_doc_id` points to an uploaded file<br>&bull; Provider Batch API, one batch per stage<br>&bull; Use it when you are grading in bulk<br>&bull; `callback_url` is optional<br>&bull; Result arrives on the webhook, or by polling `GET /assessments/{id}` |

Both return `200` immediately with `assessment_id` and `status: PROCESSING`; neither
waits on a model. The input of each method is explained in §6, and how each one
executes in §7.

---

## 3. High-level flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as POST /assessments
    participant W as Celery task
    participant P as Provider
    participant Hook as Client webhook

    C->>S: config + input + callback_url
    S->>S: validate
    S-->>C: 200 ack (assessment_id, PROCESSING)
    S->>W: hand off the run
    loop each stage (pre-filters, then assessment)
        W->>P: RESPONSE: direct call, BATCH: submit batch, then poll
        P-->>W: results
    end
    W->>Hook: POST result (§11)
```

The finished result is POSTed to `callback_url` (§11). It is required for RESPONSE
and optional for BATCH.

---

## 4. Components

```text
backend/app/
├── api/routes/assessment/api.py     POST /assessments · GET /assessments · GET /assessments/{id}
├── services/assessment/api/
│   ├── submission.py   ★ submit(): validate, persist, seed state, dispatch
│   ├── batch.py        ★ BATCH pipeline: build_pipeline · run_batch_stage · _finalize · _fail
│   ├── response.py     ★ RESPONSE pipeline: run_response_assessment
│   ├── results.py      builds the per-row results
│   ├── submission_store.py   stores and streams submission rows
│   ├── result_files.py       stage dumps · errors.jsonl · presigned urls
│   └── callbacks.py    deliver(): POST via the SSRF-guarded send_callback
├── services/assessment/validators.py   storage key helpers + row/column validation
├── crud/assessment/    assessment, execution and submission DB access
├── core/batch/         provider batch clients (openai · gemini · anthropic)
├── celery/tasks/job_execution.py   run_assessment_api_batch · run_assessment_response
└── models/
    ├── assessment/assessment_api.py   request/result models + BatchRunState
    ├── assessment/assessment.py       tables + enums
    └── config/assessment_blob.py      AssessmentConfigBlob
```

`★` = read first. Start with
[submission.py](../../backend/app/services/assessment/api/submission.py); the
pipeline engines are [batch.py](../../backend/app/services/assessment/api/batch.py)
and [response.py](../../backend/app/services/assessment/api/response.py).

---

## 5. Provider support

Grading runs on one of four providers. BATCH uses the provider's batch backend;
RESPONSE uses the same provider through its normal SDK call.

| Provider | BATCH backend |
|---|---|
| `openai` | OpenAI Batch |
| `google-aistudio` | Gemini Batch API |
| `google-gcp` | Vertex AI batch prediction |
| `anthropic` | Message Batches |

Which column types each provider can take:

| Column type | `openai` | `anthropic` | `google-aistudio` | `google-gcp` |
|---|:---:|:---:|:---:|:---:|
| `text` | ✓ | ✓ | ✓ | ✓ |
| `image` | ✓ | ✓ | ✓ | ✓ |
| `pdf` | ✓ | ✓ | ✓ | ✓ |
| `video` | ✗ | ✗ | ✓ | ✓ |
| `audio` | ✗ | ✗ | ✓ | ✓ |

A config that pairs an unsupported type with a provider is rejected when it is
saved. Attachment columns (`image`, `pdf`, `video`, `audio`) must be URLs in both
methods; base64 is not accepted.

Each provider needs its credential registered for the project (for `google-gcp`
this includes the service account key and the GCS bucket, see §8).

---

## 6. Input

### 6.1 Request body

| Field | Required | Meaning |
|---|---|---|
| `config` | yes | `{ id, version }`: the saved config version to run. It must be tagged `ASSESSMENT`. The run pins this exact version (§7). |
| `input` | yes | The submission data. Its shape selects the method (6.2 to 6.4). |
| `callback_url` | RESPONSE: yes, BATCH: no | HTTPS webhook that receives the result (§11). |
| `request_metadata` | no | Any JSON; echoed back unchanged in the webhook for correlation. |
| `experiment_name` | no | A label shown in the console. |

The columns a row may carry are declared by `input_schema` in the config (§7); the
sections below only describe how rows reach Kaapi.

### 6.2 RESPONSE: one row

`input.data` is a single object, `{column: value}`.

```json
{
  "config": { "id": "3f9b2c10-0000-4a11-8c22-1a2b3c4d5e6f", "version": 1 },
  "input": { "data": { "essay": "Rain is...", "answer_sheet": "https://cdn.example.com/1.pdf" } },
  "callback_url": "https://your-app.example.com/webhooks/assessment"
}
```

`callback_url` is mandatory (`422` if missing): the result has no other channel to
arrive on, because RESPONSE has no polling. The row is stored directly on the
`assessment.input` column; nothing is written to object storage.

### 6.3 BATCH: rows inline

`input.data` is a list with at least one object, one per row. Use it for ad-hoc
runs where there is nothing to upload first. The rows are copied to object storage
(§10) so the run can read them back later. An inline row may not carry a column
that `input_schema` does not declare.

### 6.4 BATCH: an uploaded file

`input.submission_doc_id` is the id returned by `POST /assessment/datasets` after
uploading a CSV or Excel file. Upload once, then reuse the id across runs. The file
is immutable, so the run reads it in place instead of copying it. Columns in the
sheet that `input_schema` does not declare are ignored, so the schema decides which
columns take part.

Give exactly one of `data` or `submission_doc_id` for BATCH.

### 6.5 Validation at submit

A bad request fails with `422` at submit instead of failing mid-run:

- **`callback_url`**: must be HTTPS and pass the SSRF guard (no private,
  loopback or cloud-metadata addresses).
- **Rows against `input_schema`**: a column marked `strict: true` must be present
  and non-blank; any other column may be omitted or blank. The error names the
  offending row.
- **Attachment columns** (`image`, `pdf`, `video`, `audio`): the value must be an
  `http(s)://` URL or a `gs://bucket/key` reference (see §8). A URL whose file
  extension contradicts the column type is also rejected.

---

## 7. Config and pipeline

### 7.1 The config

This is the only section that describes `AssessmentConfigBlob`
([assessment_blob.py](../../backend/app/models/config/assessment_blob.py)). A run
uses one `ASSESSMENT`-tagged config, shaped like this:

```json
{
  "input_schema": {
    "essay": { "type": "text", "strict": true },
    "answer_sheet": { "type": "pdf", "format": "url" }
  },
  "pre_filters": {
    "topic_relevance": {
      "provider": "openai",
      "params": { "model": "<model-id>", "instructions": "<topic criteria>" },
      "stop_on_fail": true
    }
  },
  "assessment": {
    "provider": "openai",
    "type": "text",
    "params": {
      "model": "<model-id>",
      "instructions": "<the rubric>",
      "submission": "Essay:\n{essay}",
      "json_output_schema": { "type": "object", "properties": {} }
    }
  }
}
```

| Field | Required | Meaning |
|---|---|---|
| `input_schema` | yes, non-empty | The typed columns of a submission: `{ type, format, strict }` each. `type` is `text`, `image`, `pdf`, `video` or `audio`; `strict: true` means the column must be present and non-blank in every row. |
| `assessment` | optional | The grading call. `provider`, `type: text`, and `params`: `model`, `instructions` (the rubric), `submission` (the per-row prompt template, non-empty) and an optional `json_output_schema` (the exact output shape, an object-typed JSON schema; omit it for free text). |
| `pre_filters` | optional | Today only `topic_relevance`: its own LLM call with its own `provider` and `params` (`instructions` required, `submission` optional) and `stop_on_fail`. |

Rules checked at config save:

- **At least one of `pre_filters` or `assessment` must be present.** A config with
  neither is rejected. Only declared stages end up in the pipeline.
- Every `{column}` placeholder in a `submission` template must exist in
  `input_schema`.
- A column type the chosen provider cannot take (§5) is rejected.

**Versioning.** A config is never edited in place; every change adds a version, and
an assessment pins its `config_id + config_version`. A later edit cannot change a
finished result. Deleting a version is a soft delete with **no reference check**: a
run that pinned it cannot load its config on the next step and goes to `FAILED`.

### 7.2 Stages

`build_pipeline` ([batch.py](../../backend/app/services/assessment/api/batch.py))
orders whichever stages the config declares as
`GATE pre-filters → PASS_THROUGH pre-filters → ASSESSMENT`.

```mermaid
flowchart LR
    Rows["all rows"] --> Gate{"GATE stage\n(e.g. topic relevance)"}
    Gate -->|verdict pass| PT["PASS_THROUGH stage\nrecord a verdict, drop nothing"]
    Gate -->|verdict fail| Gated["gate_passed = false"]
    PT --> Assess["ASSESSMENT stage\ngate-passed rows only"]
    Assess --> Res["result per row"]
    Gated -->|assessment = null\n+ pre-filter verdicts| Res
```

- **GATE** (`stop_on_fail: true`): runs on every row; a failing verdict sets
  `gate_passed = false`.
- **PASS_THROUGH** (`stop_on_fail: false`): runs on every row, records a verdict,
  drops nothing.
- **ASSESSMENT** (only if configured): always last, runs only on `gate_passed`
  rows. Gated rows get `assessment: null` plus their pre-filter verdicts.

**Pre-filter only.** There is no grading stage. Every row's result has
`assessment: null` and carries just its `pre_filter` verdicts.

**Assessment only.** There are no verdicts, so no row is gated and every row is
graded; `pre_filter` is null.

### 7.3 BATCH execution: `run_batch_stage`

Each Celery step moves the run one stage forward, based on `stage_status` in the
execution state (§9).

```mermaid
flowchart TD
    Start["run_batch_stage"] --> Res["load config (error → _fail)"]
    Res --> St{"stage_status?"}
    St -->|PENDING| Sub["submit stage batch"]
    Sub -->|submitted| Wait["stage_status = PROCESSING\nwait for provider"]
    Sub -->|no rows left| Adv["_advance_or_finalize"]
    St -->|PROCESSING| Chk["check batch"]
    Chk -->|still running| Wait
    Chk -->|failed| Fail["_fail → webhook"]
    Chk -->|completed| Rec["record results"] --> Adv
    Adv -->|more stages| Nxt["next stage, PENDING"] --> Sub
    Adv -->|last stage| Fin["_finalize → webhook"]
```

At most one batch is in flight per run. If every row was gated out, the assessment
stage submits nothing and the run finalizes with an all-gated result.

### 7.4 RESPONSE execution: `run_response_assessment`

[response.py](../../backend/app/services/assessment/api/response.py) runs every
stage in order inside **one Celery task** (`default` queue), with a direct SDK call
per stage and no polling:

```mermaid
sequenceDiagram
    participant T as Celery task
    participant P as Provider SDK
    participant DB as Postgres
    participant H as Client webhook

    T->>DB: lock the run row
    loop each pre-filter, then the assessment
        T->>P: _run_stage (direct SDK call)
        P-->>T: response
        T->>DB: save stage progress
    end
    T->>DB: _finish (status + result)
    T->>H: deliver
```

It reuses BATCH code: `build_stage_requests` builds the same request shape (sent as
a normal call instead of a batch line), and `parse_one` / `parse_verdict` read the
response. The result is stored in the execution state as `state["result"]`; no
stage dump files are written.

### 7.5 Idempotency

Every step first locks the execution row with `SELECT ... FOR UPDATE SKIP LOCKED`,
so a second task for the same run exits immediately. A terminal run exits on its
status. For BATCH, a later redelivery resumes from `stage_status`: it re-checks an
in-flight batch or re-submits a stage that was never sent. RESPONSE has no resume
point; it is one task.

---

## 8. Attachment storage routes

An attachment column holds a **reference**, not the file. Kaapi never downloads,
uploads or stores the media; the provider fetches it itself. How a reference is
resolved depends on where the file lives:

| Route | Reference | Status |
|---|---|---|
| Direct URL | `http(s)://...` | Supported. Passed to the provider unchanged, so it must be reachable by the provider. |
| Google Cloud Storage | `gs://bucket/key` | Supported (8.1). |
| AWS S3 | `s3://bucket/key` | Planned, not implemented. |
| Other object stores | n/a | Planned, not implemented. |

### 8.1 Google Cloud Storage (`gs://`)

`gs://` values are resolved once per stage, when the requests are built, by
[`rewrite_gcs_attachment_urls`](../../backend/app/services/assessment/utils/attachments.py)
→ [`resolve_attachments`](../../backend/app/services/buckets/attachments.py). The
strategy depends on the **run's provider**:

```mermaid
flowchart TD
    Row["attachment value"] --> Check{"gs:// URI?"}
    Check -->|no, http/https| Pass["pass through unchanged"]
    Check -->|yes| Prov{"provider is\ngoogle-gcp?"}
    Prov -->|yes: NATIVE| Native["keep gs://\nfileData.fileUri = gs://bucket/key"]
    Prov -->|no: SIGNED_URL| Dedup["collect distinct gs:// URIs\nin the stage"]
    Dedup --> Sign["one bulk call:\nget_bulk_signed_urls"]
    Sign --> Https["GCS V4 signed HTTPS URL\n(expires in 24h)"]
    Native --> Provider["provider fetches the file"]
    Https --> Provider
    Pass --> Provider
```

- **NATIVE** (`google-gcp`): Vertex reads the object from GCS itself, so the raw
  `gs://` string goes straight into the request. No signing.
- **SIGNED_URL** (`openai`, `anthropic`, `google-aistudio`): these cannot read
  `gs://`, so each distinct URI in the stage is turned into a time-limited V4
  signed HTTPS URL. All URIs of a stage are deduplicated and signed in one bulk
  call, not per row.
- **Expiry.** A signed URL lives 24 hours (`MAX_SIGNED_URL_EXPIRY_SECONDS`). This is
  both the requested expiry and the hard cap; there is no setting for a longer one.
- **Permissions.** The service account in the project's `google-gcp` credential
  (`sa_key`, with `gcs_bucket`) needs `storage.objects.get` on the bucket for both
  paths: Vertex reads with it, and the signed URL is only as valid as the account
  that signed it.

### 8.2 AWS S3 and others

Not implemented. New routes plug in at the same point: resolve a reference into
something the run's provider can fetch (§8.1 is the template), before the requests
are built.

---

## 9. Data model

```mermaid
flowchart TD
    Cfg["config (tag=ASSESSMENT)\nconfig_version.config_blob"]
    Sub["assessment_submission\nuploaded rows (optional)"]
    A["assessment (parent)\nmethod · status · pointers"]
    R["assessment_run (execution)\nconfig pin + state (JSONB)"]
    BJ["batch_job\none per stage"]
    S3["object storage\nrows · stage dumps · errors"]

    Cfg -->|config_id + version| R
    Sub -->|submission_id| A
    A --> R
    R -->|stage_batches| BJ
    A -.->|object_store_url pointers| S3
```

Postgres holds state and pointers; object storage holds content. Submission rows
and model outputs are never written to a database column (the one exception is a
RESPONSE row, below).

| Table | Holds |
|---|---|
| `assessment` | `method`, `status`, org/project, `experiment_name`. BATCH: `submission_input` (url of inline rows) and `result_files` (`stage → {object_store_url}`, filled as stages complete). RESPONSE: the single row in the `input` JSONB column; both pointers empty. Always exactly one child execution. |
| `assessment_submission` | An uploaded file: `name`, `description`, `total_items`, `object_store_url`. An assessment points at it with `submission_id` and leaves `submission_input` null. |
| `assessment_run` | The config pin (`config_id + config_version`), `total_items`, `batch_job_id`, and the **execution state** (`execution` JSONB). |
| `batch_job` | Provider ids, provider status, the config used, `raw_output_url`. No request or response bodies. |

### Execution state (`BatchRunState`)

Defined in [assessment_api.py](../../backend/app/models/assessment/assessment_api.py)
and used by both methods. It holds: `pipeline`, current `stage` and `stage_status`
(`PENDING | PROCESSING | COMPLETED | FAILED`), `stage_batches` (stage → batch job
id), `stage_output_urls`, `stage_errors`, per-stage `verdicts` and `counters`,
per-row `gate_passed` flags, `provider` / `model`, `input_schema`, `callback_url`
and `request_metadata`. RESPONSE additionally stores `result`, and never fills
`stage_batches` or `stage_output_urls`.

Per-row gate verdicts live here so a gated row can be reported without re-reading
any dump.

---

## 10. Persistence and storage layout

### 10.1 Reading rows

`open_submission_rows`
([submission_store.py](../../backend/app/services/assessment/api/submission_store.py))
streams rows as JSONL and hides their origin: inline BATCH rows come from
`assessment.submission_input`, uploaded ones from the submission's parsed file. A
storage failure raises `SubmissionUnavailableError`, which is retried, not fatal.

### 10.2 Layout

Everything is written through
[core/cloud/storage.py](../../backend/app/core/cloud/storage.py), which prefixes
every key with the project's `storage_path` and rejects absolute paths, so code
cannot write outside its own project. Key helpers live in
[validators.py](../../backend/app/services/assessment/validators.py)
(`assessment_prefix`, `stage_batch_prefix`, `submission_prefix`,
`submission_rows_url`); nothing builds a key by hand.

```
{bucket}/{project.storage_path}/
├── assessment/
│   └── {assessment_id}/
│       ├── submission.jsonl             rows, when sent inline
│       ├── batch-{batch_job_id}/
│       │   └── results.jsonl            one stage's raw provider dump
│       └── errors.jsonl                 the run's error dump, only if there is something to report
└── assessment/submissions/
    └── {submission_id}/
        ├── {uploaded file}.csv|xlsx     the upload, unchanged
        └── submission.jsonl             rows parsed at upload
```

| Object | Written by | Recorded in |
|---|---|---|
| `submission.jsonl` (inline) | `upload_submission_rows`, at submit | `assessment.submission_input` |
| uploaded file + its `submission.jsonl` | the submission upload path | `assessment_submission.object_store_url` |
| `batch-{id}/results.jsonl` | `process_completed_batch` (`stage_batch_prefix` sets the path) | `batch_job.raw_output_url`, `stage_output_urls[stage]`, `assessment.result_files[stage]` |
| `errors.jsonl` | `build_and_upload_errors`, at terminal time | `assessment.result_files["errors"]` |

- **One dump per stage.** Recorded as soon as the stage completes
  (`record_stage_dump`), so earlier stages are durable before the run ends.
  `result_files` is keyed by stage name: `topic_relevance`, `assessment`, plus
  `errors`.
- **`errors.jsonl` is one readable file.** Each line has a `type`:
  `execution_error`, `row_error`, `provider_error_file` or
  `provider_error_file_unavailable`.
- **Presigned, never public.** Result files are only handed out as signed URLs in
  the webhook metadata (24h max); the objects stay private.
- **Retention.** Objects expire through a lifecycle rule on the prefix (the same
  mechanism as `PENDING_TTL_DAYS` in
  [storage.py](../../backend/app/core/cloud/storage.py)). DB rows outlive them, so a
  pointer can outlive its file; reading it after expiry fails.
- `GET /assessments/{id}` builds its rows by reading the stage dumps from storage
  on each call. `include_input=true` also re-reads the submitted rows, so leave it
  off in a tight poll loop.

---

## 11. Delivery: webhook callback

The finished result is delivered by **POSTing to the request's `callback_url`**.
Both
methods use the same sender, `send_callback`
([callbacks.py](../../backend/app/services/assessment/api/callbacks.py)), and the
same envelope.

### 11.1 The envelope

```json
{
  "success": true,
  "data": {
    "assessment_id": "0b8f6c0e-...",
    "status": "COMPLETED",
    "data": {
      "total_items": 2,
      "counts": { "assessed": 1, "filtered": 1, "errors": 0 },
      "items": [
        {
          "output": {
            "assessment": { "score": 8 },
            "pre_filter": { "topic_relevance": { "verdict": true, "reasoning": "...", "error": null } }
          },
          "error": null
        },
        {
          "output": {
            "assessment": null,
            "pre_filter": { "topic_relevance": { "verdict": false, "reasoning": "...", "error": null } }
          },
          "error": null
        }
      ]
    },
    "request_metadata": { "batch": "class7-term1" }
  },
  "error": null,
  "metadata": {
    "files": { "topic_relevance": "https://...", "assessment": "https://...", "errors": null }
  }
}
```

| Field | Meaning |
|---|---|
| `success` | `false` only when the run's status is `FAILED`. |
| `data.assessment_id` | The id from the submit ack. Also the idempotency key (11.3). |
| `data.status` | Terminal status: `COMPLETED`, `COMPLETED_WITH_ERRORS` or `FAILED`. |
| `data.data` | The result. BATCH: `AssessmentBatchResult` (`total_items`, `counts` of `assessed` / `filtered` / `errors`, and one item per row in submission order). RESPONSE: a single `AssessmentResult`, `{ output, error }`, in place of that object. `null` when the run failed before producing one. |
| `data.request_metadata` | The caller's own `request_metadata`, unchanged. |
| `error` | The failure message when the run failed, else `null`. |
| `metadata.files` | Presigned URLs (24h) of the stage dumps and `errors`, keyed by stage name. `null` for a file that does not exist. For RESPONSE all three are `null`, since it writes no files. |

An item's `output.assessment` is a dict when the config has a `json_output_schema`,
a string for free-text output, and `null` for a gated row, for a row whose call
failed, and for every row of a pre-filter-only config. `output.pre_filter` is `null`
when no pre-filter is configured.

**Terminal status.** For BATCH, `_finalize` derives it from the rows: all errored →
`FAILED`, some → `COMPLETED_WITH_ERRORS`, none → `COMPLETED`; it saves the result
files first and delivers only after. For RESPONSE, a failed assessment call →
`FAILED`; a failed pre-filter call → `COMPLETED_WITH_ERRORS`.

**Presign is best-effort.** If one file cannot be presigned only that entry is
dropped; if the whole metadata step fails the result is delivered without
`metadata`. A metadata problem never costs the client its result.

### 11.2 Signing with HMAC

If the project has a `webhook_secret` credential, every request is signed with
HMAC-SHA256. Without one, requests are sent unsigned.

**Setting up the secret**

1. Choose a long random string, and keep it in the receiver's own secret store.
2. Register it once per project with the credentials API:
   `POST /credentials` with `{"credential": {"webhook_secret": {"webhook_secret": "<secret>"}}}`.
3. To rotate it, `PATCH /credentials` with the new value, then update the receiver.

**What Kaapi sends**

- Headers: `Content-Type: application/json`, `X-Webhook-Signature` and
  `X-Webhook-Timestamp`.
- The body is compact JSON (no spaces after separators).
- `X-Webhook-Timestamp` is the Unix time in **milliseconds**.
- `X-Webhook-Signature` is the lowercase hex of
  `HMAC-SHA256(secret, "<timestamp>." + raw_body)`: the timestamp, a dot, then the
  exact body bytes.
- The request is **re-signed on every retry**, so the timestamp is always fresh.

**How the receiver should verify**

1. Read the **raw body bytes** before any JSON parsing; re-serialising the parsed
   JSON will not match.
2. Rebuild the signing string: the `X-Webhook-Timestamp` value, a `.`, then the raw
   body.
3. Compute HMAC-SHA256 with the shared secret and hex-encode it.
4. Compare with `X-Webhook-Signature` using a constant-time comparison.
5. Reject the request if the timestamp is too old (for example more than 5
   minutes), to stop replays.
6. Answer with a `2xx` status once the body is accepted.

### 11.3 Delivery behaviour

- **URL guard.** The `callback_url` is checked at submit and again when sending:
  HTTPS only, no private or loopback addresses, DNS-rebinding protection,
  redirects not followed, strict timeouts.
- **Retries.** Up to 4 attempts with exponential backoff (waits capped at 10
  seconds), on network errors and on any non-`2xx` response. A `3xx` counts as
  failure because redirects are not followed.
- **At least once.** A retry after a slow `2xx`, or a duplicate Celery task, can
  produce the same callback twice. The receiver must be idempotent, using
  `assessment_id` as the key.
- **Audit trail.** Each delivery is recorded in `webhook_log` (status, attempts,
  response code, latency). Only the caller's `request_metadata` is stored, never the
  payload.

---

## 12. Failure modes

| Concern | Behaviour |
|---|---|
| **Bad `callback_url`** | Rejected `422` at submit, so a finished run is never left with nowhere to send its result. |
| **Bad row or config** | Rows are checked against `input_schema` at submit (`422`, names the row). Template placeholders and provider/type pairs are checked earlier, at config save. |
| **Provider, credential or network error on submit** | BATCH: `_fail` → `FAILED`, result files saved, failure webhook sent. RESPONSE: the error is caught, the run is marked `FAILED` and a failure webhook is sent. |
| **Provider error on one RESPONSE stage** | Caught per stage. A failed pre-filter **fails open** (the row is not gated; the error is reported on that stage) and the run ends `COMPLETED_WITH_ERRORS`. A failed assessment stage marks the run `FAILED`. |
| **Transient status-check error (BATCH)** | Retried later; a running batch is never failed for a transient error. An unreadable stored submission leaves the stage `PENDING` to retry. |
| **All rows gated out (BATCH)** | No batch is submitted; the run finalizes with an all-gated result and is still delivered. |
| **Duplicate task delivery** | See §7.5. `_finalize` and `_fail` carry no "already delivered" marker, so a duplicate that lands after completion can send a second webhook. |
| **Webhook not delivered** | After 4 attempts Kaapi gives up and `webhook_log` shows `FAILED`. BATCH: the result stays readable through `GET /assessments/{id}` and its stage dumps. RESPONSE: the result is kept only in the execution state, with no GET to read it back. |
| **Result-file upload failure** | `finalize_result_files` never raises and is idempotent. A failed dump costs that file, not the run, which still goes terminal and delivers. |

---

## 13. Experimental: duplicate detection

Duplicate detection checks one new submission against earlier entries and reports
whether it is a duplicate. It lives under the same module and route tag
(`Assessment (Experimental)`) but is a **separate flow**, not a stage of the §7
pipeline:

| | Assessments (§1 to §12) | Duplicate detection |
|---|---|---|
| Endpoint | `POST /assessments` | `POST /assessments/duplicates` |
| Input | Rows with typed columns | One `query` text |
| Config | One config, optional pre-filter and assessment | **Two** `ASSESSMENT` configs, `strict` and `lenient` |
| Model call | Provider SDK or Batch API | Gemini with a Vertex AI RAG vector store (`google-gcp` only) |
| Result | Per-row `AssessmentResult` | `strict` yes/no plus the matched entry, `lenient` ranked matches with scores |

- **Two checks in one request.** *Strict* answers "is this an exact duplicate?"
  against one vector store. *Lenient* answers "what is similar?" against another and
  returns a score from 1 to 5 per match. They run at the same time.
- **Feature-flagged.** Every route needs the `DUPLICATE_DETECTION` feature flag.
- **Async, webhook delivery.** `POST` returns `202` with a job id (an
  `assessment_id`) and status `PENDING`; the result is POSTed to the required
  `callback_url`, signed the same way as §11.2. `GET /assessments/duplicates/{id}`
  returns one job's status and results so far, for a single lookup after a missed
  webhook.
- **Citations are never invented.** The model cites candidates by label (`C1`,
  `C2`, ...) and the code swaps each label for the stored entry's full text. A label
  the model was not given is an error for that check.
- **Validated at submit.** A config that cannot run a check (wrong provider, missing
  params or output fields) is rejected with `422`.

Check design, config fields, scoring and examples live in the service README:
[duplicate_detection/README.md](../../backend/app/services/assessment/duplicate_detection/README.md).

---

## Related

- `kaapi-evaluations-ARCHITECTURE.md`: the sibling module that scores a model
  against known-correct answers instead of scoring submissions; shares the
  `core/batch/` provider layer.
- `kaapi-llm-call-ARCHITECTURE.md`: the single-call endpoint whose versioned
  config store backs assessment configs (`tag=ASSESSMENT`).
