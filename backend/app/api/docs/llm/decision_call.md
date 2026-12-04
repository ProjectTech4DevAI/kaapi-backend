Start a Decision call: one typed question about text or images, answered with a single label from the config's choices.

The config must be tagged `DECISION` (or be a decision config blob); anything else is rejected with `422` before a job is created. Input is text and/or images only (at most 4 images, `https` URLs or base64 up to 5 MB each, 10 MB in total, `mime_type` required).

The result arrives on `callback_url`, or by polling `GET /decisions/call/{job_id}`. Its `output` is `{"type": "decision", "content": {"decision_type", "choice", "confidence", "probabilities"}}`.
