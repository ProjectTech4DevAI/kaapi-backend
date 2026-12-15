Fetch a BATCH assessment's status and signed URLs of its files.

Safe to poll while the run is in flight. The response carries the same metadata as a
list row plus `files`, a map of signed URLs (valid for one day); a field is `null` when
the file does not exist yet:

- `topic_relevance` — the pre-filter stage's raw provider output, once that stage completes.
- `assessment` — the assessment stage's raw provider output, once that stage completes.
- `errors` — `errors.jsonl`, written before the run turns terminal, when something failed.
- `input` — the submitted rows (`submission.jsonl`).

Rows are not returned inline. Each line of a provider output file names its row in
`custom_id` as `row_<index>` (the position in the original submission), for every
provider. `input` points to the parsed `submission.jsonl`; for an upload stored before
that file existed, it points to the original uploaded file instead.

Stop polling once `status` is `COMPLETED`, `COMPLETED_WITH_ERRORS` or `FAILED`. On a
failed run, `error` carries the reason.

Returns 404 when the assessment does not exist in this project, and 422 when it is not
a BATCH assessment.
