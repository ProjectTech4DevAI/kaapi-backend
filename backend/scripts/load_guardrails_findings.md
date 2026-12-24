# Guardrails load test: findings, inferences and caveats

Run: 2026-12-17, about 60 requests/min for about 5 minutes against staging, `POST /api/v1/guardrails` with an inline `pii_remover` config and a webhook callback (ngrok tunnel to a local listener).
Client times are IST in the terminal log; server CSV times are UTC (11:06 UTC = 16:36 IST).

Sources: terminal log from `load_guardrails.py`, `validator_log_load_testing.csv`, `webhook_log_guardrails_loadtest.csv`.

## Headline

- Steady state, **POST sent -> webhook received is about 1.15 s (p50), about 1.9 s (p90), about 2.2 s (p95)**.
- The full run looked much worse (p50 2.41 s, p90 22.58 s, p95 27.53 s) because staging was redeployed mid-run.
- All 278 accepted jobs were delivered and none failed. The 24 requests that returned 502 are the gap between 302 sent and 278 callbacks.

## Incident timeline (what happened)

| Time (IST) | Event |
|---|---|
| 16:36:05-16:37:45 | Normal, e2e about 1.0-1.5 s, with a few isolated 12-28 s stragglers |
| 16:37:47-16:38:09 | Latency creeping up (2-8 s) |
| 16:38:10-16:38:34 | 24 consecutive 502s from the API |
| 16:38:35-16:40:16 | Jobs accepted, callbacks very late (up to 58 s) then draining |
| 16:40:16 onward | Back to normal, about 1.0-1.2 s |

Evidence of the redeploy: the validator log has no rows between 11:08:10.86 and 11:09:03.04 UTC (about 52 s). Three jobs sent at about 11:08:06-08 only ran their validators at 11:09:03, after the restart, and their webhooks landed about 57 s after they were sent.

## Latency breakdown (clean window)

"Clean" = webhook rows for the final ngrok run only, excluding 11:07:47-11:10:16 UTC (the incident window). 151 of the 279 rows remain.

| Metric | p50 | p90 | p95 |
|---|---|---|---|
| Validator wall clock (`validator_log.duration_ms`) | 15 ms | 24 ms | 29 ms |
| Webhook POST time to receiver (`webhook_log.latency`) | 87 ms | 108 ms | 126 ms |
| Validator row logged -> webhook row logged | 245 ms | 351 ms | 393 ms |
| End to end, client POST -> payload received | about 1.15 s | about 1.9 s | about 2.2 s |

Unfiltered, validator -> webhook row was 300 / 485 / 735 ms (p50 / p90 / p95).

### Where the roughly 1.15 s goes (p50, inferred)

- Validator: about 15 ms. Not a bottleneck.
- Webhook delivery to the receiver: about 87 ms.
- Server work between validator finishing and the webhook send starting: about 160 ms (245 ms minus 87 ms).
- Everything before the validator: about 0.9 s. This includes the client-measured submit call (about 0.65 s p50: network, TLS, job insert, enqueue) and queue wait / worker pickup.

## Caveats and approximations

- **End-to-end percentiles are hand-tallied.** They were computed from the pasted terminal log by hand-transcribing 139 callbacks (89 before the incident, 50 after), not from a saved file. Treat them as accurate to a few hundredths of a second. They include the client's network and the ngrok tunnel hop, so they read slightly high.
- **Pairing is by order.** The validator log has `request_log_id`, not the client `rid`, so validator rows were paired to webhook rows by sorted order (no negative gaps, 279 rows each). This is safe in the clean window and unreliable during the incident burst.
- **Webhook timestamp assumption.** The "validator -> webhook" gap and the 160 ms server-work estimate assume `webhook_log.inserted_at` is stamped after the send completes. If it is stamped before the send, the server-work figure is about 87 ms higher.
- **Pre-validator time is not split.** The 0.9 s before the validator can't be divided into API time, queue wait and worker pickup from these files. The `jobs` table `inserted_at` per job would give that split.
- **Isolated stragglers are not removable server-side.** The 12-28 s outliers (for example `8a868ae9`, `ad37a87f`) show normal validator and webhook latency and `attempt_count` 1, so they are not retries. The delay was before the validator ran (queue or worker pickup). Their cause is unexplained. In the end-to-end figures they were removed by a ">10 s" rule.
- **Cause of the incident is inferred.** A staging redeploy (stated by the tester) fits the 52 s validator gap and the 502 burst. Latency also rose for about 20 s before the 502s (e2e 2-8 s, validator -> webhook gap 600-890 ms), which suggests overload or a restart in progress. This was not confirmed from deploy or ECS logs.
- **Other runs in the CSVs are excluded.** The Svix (118 rows) and `0115...` ngrok (11 rows) webhook rows are earlier test runs.
- **Single run, single payload.** One run at about 60 req/min with one short text. This says nothing about higher rates, longer text or other validators.

## Suggested follow-ups

1. Check ECS or pod events and worker logs around 11:08 UTC for the restart and its cause (OOM, deploy or scaling).
2. Pull `jobs.inserted_at` for the run to split the 0.9 s pre-validator time.
3. Re-run without a deploy for a clean headline number.

---

# Run 2 (no redeploy): 300 requests, 17:34:35-17:39:42 IST

Run: about 60 requests/min for 5 minutes, same payload and config as run 1. 300 sent, 300 HTTP 200, 300 callbacks, all `success=True`. No 502s.
Server data: `validator_log_1735.csv` and `webhook_log_1735.csv`, filtered to 12:04:30-12:09:50 UTC and the `4282-…ngrok` URL. That leaves 300 validator rows and 300 webhook rows, all `DELIVERED`, all `attempt_count` 1.

## Percentiles

Server-side rows are computed from the CSVs. Client-side rows are computed from the per-request lines of the run 2 terminal log, using the script's own nearest-rank method, so p50/p90/p95 match what it printed.

| Metric | p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|
| End to end round trip, POST sent -> callback received (all 300) | 1.15 s | 1.84 s | 10.84 s | 14.56 s | 26.32 s |
| End to end round trip, 284 jobs under 10 s (16 stragglers excluded) | 1.13 s | 1.54 s | 1.83 s | 3.75 s | 4.98 s |
| Client submit call (POST -> HTTP 200) | 0.67 s | 0.74 s | 0.76 s | 0.92 s | 1.04 s |
| Validator duration (`validator_log.duration_ms`) | 15.0 ms | 23.1 ms | 27.1 ms | 85.0 ms | 93.0 ms |
| Webhook POST time to receiver (`webhook_log.latency`) | 89.7 ms | 103.7 ms | 130.9 ms | 169.9 ms | 180.9 ms |

The end-to-end figures include the client's network and the ngrok hop, so they read slightly high. Mean end to end is 1.94 s with stragglers. Run 1's clean window gave a validator of 15 / 24 / 29 ms and a webhook of 87 / 108 / 126 ms, so the server-side numbers reproduce.

## Stragglers (why the end-to-end p95 is 10.84 s)

- 16 of 300 jobs (5.3%) took 10-26 s end to end. Fourteen took 10.4-14.6 s and two took about 25 s (`22ba9099` 26.3 s, `a0c79e29` 25.0 s).
- The stragglers' validator duration, webhook time and validator-to-webhook gap are all normal, and `attempt_count` is 1. Example: `0fc78e6d`, 12.79 s end to end, had its validator row at 12:09:42.281 and its webhook row at 12:09:42.534.
- So the 10-15 s is spent after the API accepts the job and before the validator starts: queue, broker delivery or worker pickup. It is not validator time, webhook delivery or webhook retries.
- The delays cluster around 12-13 s, and the two 25 s jobs are about twice that. That points to a timer or a redelivery, not random queueing.
- A straggler's validator row usually sits within about 50 ms of a normal job's row, so a worker was free at the time. The stuck job just wasn't delivered to it.
- Celery config (`worker_prefetch_multiplier=1`, `task_acks_late=True`, task time limits 300/600 s) does not explain a 12 s delay, and I found no beat sweeper or retry timer in the code I grepped. The cause is not identified.

## Caveats (run 2)

- Validator rows carry `request_log_id`, not the client `rid`, so validator rows were paired to webhook rows by sorted order. The smallest validator-to-webhook gap is 224 ms, so no pair is negative.
- The two client-side rows (submit and end to end) come from the terminal log, not a saved file. Their p95 and max values are the script's own output.
- A single run at one rate with one payload.

## Follow-ups (run 2)

1. Pull `jobs.inserted_at` and worker logs for `0fc78e6d`, `c5b6e37f`, `22ba9099` and `a0c79e29` to see when the task was created and when it started.
2. Check worker logs around 12:09:30-12:09:42 UTC for a restart, a connection reset or a redelivery.

---

# Run 3 (prod, `pii_remover` only): 304 requests, 15:10:12-15:15:12 IST

Run: about 60 requests/min for 5 minutes against `https://api.kaapi.ai`, inline `pii_remover` config, webhook callback via ngrok. 304 sent, 304 HTTP 200, 304 callbacks, all `success=True`. No 502s. An earlier 10-request smoke run (tunnel `5260...`, 15:08) is excluded.
Server data: `val_log_prod_300.csv` and `webhook_log_prod_300.csv` (UTC; 15:10 IST = 09:40 UTC), webhook rows filtered to `resource_type = GUARDRAILS`.

## Percentiles

| Metric | p50 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|
| End to end round trip, POST sent -> callback received (all 304) | 0.65 s | 0.72 s | 0.76 s | about 0.92 s | 3.62 s |
| Client submit call (POST -> HTTP 200) | 0.65 s | 0.73 s | 0.83 s | n/a | 3.92 s |
| Validator duration (`validator_log.duration_ms`, 300 rows) | 18 ms | 31 ms | 33 ms | 41 ms | 50 ms |
| Webhook POST time to receiver (`webhook_log.latency`, 284 rows) | 59.9 ms | 68.6 ms | 71.0 ms | 78.9 ms | 214.5 ms |
| Validator row logged -> webhook row logged (284 paired rows) | 93 ms | 107 ms | 113 ms | 154 ms | 250 ms |

## Headline

- Steady state is **about 0.65 s p50, 0.72 s p90, 0.76 s p95** end to end. 303 of 304 requests finished in under 1 s.
- Run 2 (staging) was 1.15 / 1.84 / 10.84 s with 16 stragglers of 10-26 s. Prod has **one** straggler, 3.62 s (`f815eb2b`), and no 10 s+ delays.
- All 284 webhook rows are `DELIVERED` on `attempt_count` 1. All 300 validator rows are `FAIL` with a fixed phone number, which is the expected outcome for this payload (`on_fail: fix`).

## What the numbers say

- The validator (18 ms) and webhook delivery (60 ms) are small. Server-side work after the validator is about 93 ms, so most of the 0.65 s is before the validator runs: network, TLS, job insert, enqueue and worker pickup.
- End to end is about equal to the submit call time, and many callbacks arrive *before* the HTTP 200 returns (the callback log line precedes the send line). The job is finished by the time the API response reaches the client, so the submit latency is mostly the request path, not queue wait.
- Four requests had a slow submit but a normal callback: `01595078` (submit 1.76 s, e2e 0.71 s), `a7373708` (1.51 s, 0.75 s), `a44c5665` (1.38 s, 0.62 s) and `125ec96a` (1.21 s, 0.71 s). The response was delayed after the job had already run, so this is HTTP response or ngrok path time. It is not job time.
- The one straggler, `f815eb2b` (submit 3.92 s, e2e 3.62 s): its validator row (22 ms, 09:42:03.433) and webhook row (63 ms, 09:42:03.531) look normal. So the 3.4 s or so was spent before the validator started, as in run 2, but this time it is a single event.
- Prod vs staging (run 2): validator 18 vs 15 ms p50 and 33 vs 27 ms p95, webhook 60 vs 90 ms p50. Server-side work is comparable. The difference is in the pre-validator path.

## Caveats (run 3)

- **Client percentiles are partly hand-derived.** p50 / p90 / p95 / max for submit and end to end are the script's own output. The end-to-end p99 (about 0.92 s) was read by eye from the pasted log, because the script does not print p99 and the log was not saved to a file. Treat it as approximate.
- **Both CSV exports are capped at 300 rows.** The validator file has 300 of 304 rows (the oldest 4 are missing). The webhook file has 300 rows total, 16 of them `DUPLICATE_DETECTION` rows from another project (`sidp.editn.in`), which leaves 284 `GUARDRAILS` rows (the oldest 20 requests are missing). Validator percentiles use 300 rows and webhook percentiles use 284.
- **Pairing is by order, aligned at the tail.** Validator rows have `request_log_id`, not the client `rid`, so the last 284 validator rows were paired with the 284 webhook rows by sorted order. Gaps are all positive (minimum 75 ms) and the last pair is 98 ms apart, so the alignment looks right, but it is not an exact join.
- **Webhook timestamp assumption.** As in run 1, the 93 ms validator -> webhook figure assumes `webhook_log.inserted_at` is stamped after the send completes.
- **The cause of the 3.6 s straggler is unknown.** `jobs.inserted_at` or worker logs for `f815eb2b` would show whether it waited in the queue or on pickup.
- **Client and ngrok effects.** End-to-end and submit times include the client's network and the ngrok hop, so they read slightly high. Prod is called from a laptop, not from inside AWS.
- **Single run, single payload.** One run at about 60 req/min with one short text and one validator. It says nothing about higher rates, longer text or the other validators.

## Follow-ups (run 3)

1. Pull `jobs.inserted_at` and worker logs for `f815eb2b` (about 09:42:00 UTC) to explain the 3.4 s pre-validator delay.
2. Re-export with a limit above 304 (or filter by time window) so every request has a validator and a webhook row.
3. Save the client log to a file in the script so p99 and per-request joins don't need hand transcription.
