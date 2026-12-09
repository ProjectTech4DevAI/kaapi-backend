# Kaapi Assessments — Architecture Overview

## 1. Purpose

An **assessment** grades submissions against a **rubric** using an LLM and returns
one structured result per submission. A *submission* is one item to judge; the
*rubric* is the written standard, given to the model as its instructions.

The module is domain-agnostic: the caller defines all three axes.

| Axis | Defined by | Meaning |
|---|---|---|
| **What goes in** | `input_schema` | Your own columns, each typed `text`, `image`, `pdf`, `video` or `audio`. Attachments are passed as URLs. |
| **What comes out** | `json_output_schema` | The exact JSON shape every result must have: scores, reasoning, feedback, a verdict flag — whatever you declare. |
| **Who judges** | `assessment.provider` + `params.model` | The provider and model that do the grading. |

A fixed output shape is the key part: scores can be summed, ranked and filtered
without parsing free text, and the same result can be sent back to the submitter
as feedback.

A run is a pipeline of stages: optional **pre-filters** (e.g. `topic_relevance`,
which checks the submission is on-topic) followed by one mandatory **assessment**
stage. A submission rejected by a pre-filter skips the assessment (§5).

### Two methods

`POST /assessments` serves both; the shape of `input.data` picks the method.

| | **RESPONSE** | **BATCH** |
|---|---|---|
| Input | `input.data` is one row object | `input.data` is a list of rows, or `input.submission_doc_id` points to an uploaded file |
| Model calls | Direct provider SDK calls, one Celery task for the whole run | Provider Batch API, one batch per stage, polled by Celery |
| `callback_url` | **Required** (`422` if missing) | Optional |
| Result | Callback only | Callback, plus metadata via `GET /assessments/{id}` |
| Use when | One submission, fast answer | Many submissions at once |

Both return `200` immediately (`assessment_id`, `status: PROCESSING`); neither
waits on a model.

---

## 2. High-level flow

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
    loop each stage (pre-filters → assessment)
        W->>P: RESPONSE: SDK call · BATCH: submit batch, then poll
        P-->>W: results
    end
    W->>Hook: POST result (BATCH: + presigned result files)
```

`GET /assessments/{id}` and `GET /assessments` are **BATCH only** and return
metadata (status, progress), never the graded rows. For a RESPONSE assessment,
`GET /assessments/{id}` returns `422`.

---

## 3. Components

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

## 4. Input

### Where rows come from

| Field | Method | Rows |
|---|---|---|
| `input.data` (object) | RESPONSE | One row, `{column → value}`. |
| `input.data` (list) | BATCH | Rows inline, one object per row. |
| `input.submission_doc_id` | BATCH | The id returned by `POST /assessment/datasets` after uploading a CSV/Excel file. Upload once, reuse across runs. |

`submit` turns whichever was given into one list of rows, then validates it so a
bad request fails with `422` at submit instead of mid-run:

- **`callback_url`** — must be HTTPS and pass the SSRF/private-IP guard.
- **Each row against `input_schema`** — every column must be declared, a missing
  or extra column is rejected, and the error names the row.
- **Attachment columns** (`image` / `pdf` / `video` / `audio`) — value must be an
  `http(s)://` URL or a `gs://bucket/key` reference. A URL whose file type
  contradicts the column type is also rejected.

### Provider support

| Provider | Batch backend (BATCH) |
|---|---|
| `openai` | OpenAI Batch |
| `google-aistudio` | Gemini Batch API |
| `google-gcp` | Vertex AI batch prediction |
| `anthropic` | Message Batches |

RESPONSE uses the same providers through their normal SDK calls.

| Column type | `openai` | `anthropic` | `google-aistudio` | `google-gcp` |
|---|:---:|:---:|:---:|:---:|
| `text` | ✓ | ✓ | ✓ | ✓ |
| `image` | ✓ | ✓ | ✓ | ✓ |
| `pdf` | ✓ | ✓ | ✓ | ✓ |
| `video` | ✗ | ✗ | ✓ | ✓ |
| `audio` | ✗ | ✗ | ✓ | ✓ |

A config that pairs an unsupported type with a provider is rejected when it is
saved.

---

## 5. Config and pipeline

### The config

A run uses one `ASSESSMENT`-tagged config, parsed into an `AssessmentConfigBlob`
([assessment_blob.py](../../backend/app/models/config/assessment_blob.py)):

- **`input_schema`** (required) — typed columns, `{type, format}` each. Every
  `{column}` placeholder in a `submission` template must exist here; checked at
  config save.
- **`assessment`** (required) — `provider`, `type: text`, and `params`: `model`,
  `instructions` (the rubric), `submission` (the per-row prompt template, required
  and non-empty) and an optional `json_output_schema`.
- **`pre_filters`** (optional) — `topic_relevance`. It is its own LLM call with its
  own `provider` and `params` (`instructions` required, `submission` optional)
  and a `stop_on_fail` flag.

**Versioning.** A config is never edited in place; every change is a new version,
and an assessment pins its `config_id + config_version`. A later edit cannot
change a finished result. Note that deleting a version is a soft delete with **no
reference check**: a run that pinned it fails to load its config on the next step
and goes to `FAILED`.

### Stages

`build_pipeline` ([batch.py](../../backend/app/services/assessment/api/batch.py))
orders the stages as `GATE pre-filters → PASS_THROUGH pre-filters → ASSESSMENT`.

```mermaid
flowchart LR
    Rows["all rows"] --> Gate{"GATE stage\n(e.g. topic relevance)"}
    Gate -->|verdict pass| PT["PASS_THROUGH stage\nrecord a verdict, drop nothing"]
    Gate -->|verdict fail| Gated["gate_passed = false"]
    PT --> Assess["ASSESSMENT stage\ngate-passed rows only"]
    Assess --> Res["result per row"]
    Gated -->|assessment = null\n+ pre-filter verdicts| Res
```

- **GATE** (`stop_on_fail: true`) — runs on every row; a failing verdict sets
  `gate_passed = false`.
- **PASS_THROUGH** (`stop_on_fail: false`) — runs on every row, records a
  verdict, drops nothing.
- **ASSESSMENT** — always last, runs only on `gate_passed` rows. Gated rows get
  `assessment: null` plus their pre-filter verdicts.

### BATCH execution — `run_batch_stage`

Each Celery step moves the run one stage forward, based on `stage_status` in the
execution state (§6).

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

At most one batch is in flight per run. If every row was gated out, the
assessment stage submits nothing and the run finalizes with an all-gated result.

### RESPONSE execution — `run_response_assessment`

[response.py](../../backend/app/services/assessment/api/response.py) runs every
stage in order inside **one Celery task** (`default` queue), with a direct SDK
call per stage and no polling:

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

It reuses BATCH code: `build_stage_requests` builds the same request shape (sent
as a normal call instead of a batch line), and `parse_one` / `parse_verdict` read
the response. The result is stored in the execution state as `state["result"]`;
no stage dump files are written.

### Idempotency

Every step first locks the execution row with `SELECT ... FOR UPDATE SKIP LOCKED`,
so a second task for the same run exits immediately. A terminal run exits on its
status. For BATCH, a later redelivery resumes from `stage_status`: it re-checks an
in-flight batch or re-submits a stage that was never sent. RESPONSE has no resume
point; it is one task.

### Attachment resolution (`gs://` vs signed URL)

Attachments are passed to the provider **by reference**; Kaapi never downloads,
uploads or stores the media. `http(s)://` URLs pass through unchanged. `gs://`
values are resolved once per stage by
[`rewrite_gcs_attachment_urls`](../../backend/app/services/assessment/utils/attachments.py)
→ [`resolve_attachments`](../../backend/app/services/buckets/attachments.py),
using a strategy per provider:

```mermaid
flowchart LR
    Row["attachment value"] --> Check{"gs:// URI?"}
    Check -->|no| Pass["pass through"]
    Check -->|yes| Prov{"provider is\ngoogle-gcp?"}
    Prov -->|yes: NATIVE| Native["gs:// goes into fileData.fileUri"]
    Prov -->|no: SIGNED_URL| Sign["GCS V4 signed HTTPS URL"]
```

- **NATIVE** (`google-gcp`) — Vertex reads the object from GCS itself; no signing.
- **SIGNED_URL** (all other providers) — each distinct `gs://` URI in the stage
  is signed in one bulk call (`get_bulk_signed_urls`). The URL expires after 24h
  (`MAX_SIGNED_URL_EXPIRY_SECONDS`), a fixed limit with no config option.
- The service account behind the `google-gcp` credential needs
  `storage.objects.get` on the bucket for either path.

---

## 6. Data model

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

Postgres holds state and pointers; object storage holds content. Row values and
model outputs are never stored in a database column (the one exception is a
RESPONSE row, below).

| Table | Holds |
|---|---|
| `assessment` | `method`, `status`, org/project, `experiment_name`. BATCH: `submission_input` (url of inline rows) and `result_files` (`kind → {object_store_url}`, filled as stages complete). RESPONSE: the single row in the `input` JSONB column; both pointers null. Always exactly one child execution. |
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
any dump. Reading a row's input or output otherwise costs a storage read, which is
why the `GET` endpoints stay metadata-level.

---

## 7. Storage

### Reading rows

`open_submission_rows`
([submission_store.py](../../backend/app/services/assessment/api/submission_store.py))
streams rows as JSONL and hides their origin: inline BATCH rows come from
`assessment.submission_input`, uploaded ones from the submission's parsed file.
A storage failure raises `SubmissionUnavailableError`, which is retried, not fatal.

### Layout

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
│       └── errors.jsonl                 the run's error dump, written at the end
└── assessment/submissions/
    └── {submission_id}/
        ├── {uploaded file}.csv|xlsx     the upload, unchanged
        └── submission.jsonl             rows parsed at upload
```

| Object | Written by | Recorded in |
|---|---|---|
| `submission.jsonl` (inline) | `upload_submission_rows`, at submit | `assessment.submission_input` |
| uploaded file + its `submission.jsonl` | the submission upload path | `assessment_submission.object_store_url` |
| `batch-{id}/results.jsonl` | `process_completed_batch` (`stage_batch_prefix` sets the path) | `batch_job.raw_output_url`, `stage_output_urls[stage]`, `assessment.result_files[kind]` |
| `errors.jsonl` | `build_and_upload_errors`, at terminal time | `assessment.result_files["errors"]` |

- **One dump per stage.** Recorded as soon as the stage completes
  (`record_stage_dump`), so earlier stages are durable before the run ends.
  `result_files` kinds: `results` (assessment stage), `{stage}_results`
  (pre-filter), `errors`.
- **`errors.jsonl` is one readable file.** Each line has a `type`:
  `execution_error`, `row_error`, `provider_error_file` or
  `provider_error_file_unavailable`.
- **Presigned, never public.** Result files are only handed out as signed URLs in
  the callback metadata (24h max); the objects stay private.
- **Retention.** Objects expire through a lifecycle rule on the prefix (the same
  mechanism as `PENDING_TTL_DAYS` in
  [storage.py](../../backend/app/core/cloud/storage.py)). DB rows outlive them, so
  a pointer can outlive its file; reading it after expiry fails.

---

## 8. Results and delivery

Both methods deliver an `AssessmentCallback`
(`{ assessment_id, status, data, request_metadata }`) through the shared
**SSRF-guarded, HMAC-signed** `send_callback`
([callbacks.py](../../backend/app/services/assessment/api/callbacks.py)). The send
is retried on network errors with backoff.

| | RESPONSE | BATCH |
|---|---|---|
| `data` | One `AssessmentResult` | `AssessmentBatchResult`: `total_items`, `counts` (`assessed` / `filtered` / `errors`), and one `AssessmentResult` per row |
| Envelope `metadata` | `null` (no result files) | Presigned urls: `{result_files: {kind: {signed_url}}, expires_at}` |
| Built by | `run_response_assessment` | `build_result` ([results.py](../../backend/app/services/assessment/api/results.py)) |

An `AssessmentResult` is `{ output: { assessment, pre_filter }, error }`. A gated
row has `assessment: null`.

**Terminal status.** For BATCH, `_finalize` derives it from the rows: all errored
→ `FAILED`, some → `COMPLETED_WITH_ERRORS`, none → `COMPLETED`. It persists the
result files first and only then delivers. For RESPONSE, a failed assessment call
→ `FAILED`; a failed pre-filter call → `COMPLETED_WITH_ERRORS` (see §9).

**Metadata presign is best-effort.** A failure to presign one file drops only that
entry, and a failure building the metadata delivers the result without it. A
metadata bug never costs the client its result.

---

## 9. Failure modes

| Concern | Behaviour |
|---|---|
| **Bad `callback_url`** | Rejected `422` at submit, so a finished run is never left with nowhere to send its result. |
| **Bad row or config** | Rows are checked against `input_schema` at submit (`422`, names the row). Template placeholders are checked earlier, at config save. |
| **Provider, credential or network error during submit** | BATCH: `_fail` → status `FAILED`, result files saved, failure callback sent. RESPONSE: the whole-run error is caught, the run is marked `FAILED` and a failure callback is sent. |
| **Provider error on one RESPONSE stage** | Caught per stage. A failed pre-filter **fails open** (the row is not gated; the error is reported on that stage) and the run ends `COMPLETED_WITH_ERRORS`. A failed assessment stage marks the run `FAILED`. |
| **Transient status-check error (BATCH)** | Retried later; a running batch is never failed for a transient error. An unreadable stored submission leaves the stage `PENDING` to retry. |
| **All rows gated out (BATCH)** | No batch is submitted; the run finalizes with an all-gated result and is still delivered. |
| **Duplicate task delivery** | See §5 Idempotency. `_finalize` and `_fail` carry no "already delivered" marker, so a duplicate that lands after completion can send a second callback. Treat `assessment_id` as the idempotency key. |
| **Callback not delivered** | Retried on network errors, then given up. BATCH result files stay on the assessment, so a missed callback is recoverable from storage. RESPONSE has no stored result files; the result is kept only in the execution state. |
| **Result-file upload failure** | `finalize_result_files` never raises and is idempotent. A failed dump costs that file, not the run, which still goes terminal and delivers. |

---

## Related

- `kaapi-evaluations-ARCHITECTURE.md` — the sibling module that scores a model
  against known-correct answers instead of scoring submissions; shares the
  `core/batch/` provider layer.
- `kaapi-llm-call-ARCHITECTURE.md` — the single-call endpoint whose versioned
  config store backs assessment configs (`tag=ASSESSMENT`).
