List this project's BATCH assessments, newest first.

Each row carries run metadata only: status, stage, the config id and version, and the
row count. It carries **no per-row results, counts or file URLs**. Fetch
`GET /assessments/{assessment_id}` for a single run's files.

**Filtering**

- `config_id` — return only the runs pinned to that config. Omit it for every run.
- `version` — narrow further to one version of that config. Applied only with
  `config_id`; omit it for every version.

**Pagination**

`limit` defaults to 10 (max 50); `offset` pages through. The response `metadata`
carries `total` (rows matching the filters), `limit`, `offset` and `has_more`.
