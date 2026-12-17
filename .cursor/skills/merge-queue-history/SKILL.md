<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
---
name: merge-queue-history
description: >-
  Show the recent GitHub merge-queue history of ROCm/hip-ep (or another repo).
  For the last N enqueues (default 20) list which PRs merged, which were
  removed from the queue (with GitHub's removal reason such as failed_checks /
  merge_conflict / manual, and who removed them; for failed_checks also the
  failed CI jobs with links and the cause analyzed from their logs), and which
  are still queued (in queue order, #1 first), with enqueue time, removal/merge
  time and time spent in the queue, in Beijing time. Use when the user asks to
  "check the hip-ep merge queue", "merge queue history", "哪些PR被移出merge
  queue", "which PRs merged / got kicked out of the queue", or "how long do
  PRs sit in the merge queue".
---

# Merge Queue History

Run [scripts/merge_queue_history.py](scripts/merge_queue_history.py) yourself from the workspace root. Do not only print the command. It uses the `gh` CLI (must be logged in, `gh auth status`) to:

1. page the repo-wide issue events (`/repos/{repo}/issues/events`, newest first) and
   take the most recent N `added_to_merge_queue` events;
2. fetch each PR's merge-queue timeline in one batched GraphQL query, pairing every
   enqueue with the next `RemovedFromMergeQueueEvent` / `MergedEvent` and its `reason`;
3. read the live `mergeQueue` so PRs still waiting show their state and position;
4. for every PR removed with `failed_checks`, find the merge-group CI runs
   (`event=merge_group`, branch `gh-readonly-queue/<base>/pr-<N>-<sha>`) created while it
   was queued, and list the failed check runs on those commits with their job links.
   The workflow run itself often shows "cancelled" (the group was destroyed after a job
   failed), so the report links the failed **jobs**, not just the run;
5. download each failed job's log (ANSI codes stripped, echoed step scripts skipped) and
   extract the cause: rows flagged `REGRESSION`/`FAIL` in result tables (with the
   threshold line), Python exceptions, and `[ERROR]` / `ERROR:` / `fatal error` lines.
   `*_gate` jobs that only re-raise another job's failure are marked `gate:` and left out
   of the detailed analysis.

Row order: PRs still in the queue come first, in queue order (`#1` on the top row), then
the history, newest first.

A PR that was enqueued several times shows up once per attempt (e.g. removed for
`merge_conflict`, then re-queued and merged). GitHub keeps issue events for about
90 days.

## Parameters (all optional)

- **-n / --last** — how many recent enqueues to show. Default 20.
- **--repo** — `owner/name`. Default `ROCm/hip-ep`.
- **--status** — comma list of `merged,removed,queued,unknown`.
- **--user** — only PRs whose author or enqueuer login contains this string.
- **--tz** — display timezone. Default `Asia/Shanghai` (Beijing); `utc` for UTC.
- **--branch** — branch of the live queue. Default: repo default branch.
- **--no-checks** — skip the failed-job lookup (faster).
- **--no-analyze** — list failed jobs but do not download their logs for the cause.
- **--json** — JSON output (includes raw UTC times plus local ones, and `failed_checks` per removed attempt).

Map the user's request to flags:

- "最近 N 条" / "last N" → `-n N`
- "只看被移除的" / "only removed" → `--status removed`
- "还在队列里的" → `--status queued`
- "我的 PR" / "my PRs" → `--user` with the current `gh` login (`gh api user --jq .login`)

## How to run

```powershell
python .cursor/skills/merge-queue-history/scripts/merge_queue_history.py [-n 20] [--status removed] [--user LOGIN]
```

```bash
python3 .cursor/skills/merge-queue-history/scripts/merge_queue_history.py [-n 20] [--status removed] [--user LOGIN]
```

Takes ~10-20 s.

## Output

The results are printed to the terminal as box-drawn tables:

```
Merge queue history: ROCm/hip-ep   (times in Asia/Shanghai, generated 2026-12-15 14:37)
Live queue: https://github.com/ROCm/hip-ep/queue/main  (7 PR(s) queued now)
Last 20 enqueue(s) since 12-14 14:01: MERGED 10, REMOVED 3, IN QUEUE 7

┌───────┬──────────┬─────────────┬────────────────┬──────────┬───────────┬─────────────────────────────────────┬──────────────┐
│ PR    │ Status   │ Enqueued    │ Removed/Merged │ In queue │ Enqueuer  │ Reason (removed by)                 │ Title        │
├───────┼──────────┼─────────────┼────────────────┼──────────┼───────────┼─────────────────────────────────────┼──────────────┤
│ #1820 │ IN QUEUE │ 12-15 12:24 │                │          │ mingyueli │ AWAITING_CHECKS #1                  │ feat(hip): … │
│ #2005 │ MERGED   │ 12-15 11:58 │ 12-15 13:35    │    1h36m │ amd-mingw │                                     │ perf(...): … │
│ #2052 │ REMOVED  │ 12-14 18:42 │ 12-15 00:35    │    5h53m │ amd-mingw │ failed_checks (github-merge-queue)  │ fix(tile): … │
└───────┴──────────┴─────────────┴────────────────┴──────────┴───────────┴─────────────────────────────────────┴──────────────┘

Removal reasons:
┌────────────────┬───────┐
│ Reason         │ Count │
├────────────────┼───────┤
│ failed_checks  │     2 │
│ merge_conflict │     1 │
└────────────────┴───────┘
```

If any PR was removed for `failed_checks`, a third table lists the failed CI jobs with a
short cause, followed by a per-job analysis with the evidence lines from the log:

```
Failed checks (CI of the merge group that got the PR removed):
┌───────┬─────────────┬───────────────┬──────────────────────────┬─────────┬──────────────────────────────────────────┬──────────────────────────────┐
│ PR    │ Removed     │ Workflow      │ Failed job               │ Result  │ Cause                                    │ Link                         │
├───────┼─────────────┼───────────────┼──────────────────────────┼─────────┼──────────────────────────────────────────┼──────────────────────────────┤
│ #2052 │ 12-15 00:35 │ Windows Build │ gpu_test / genai_accura… │ failure │ regression vs main: Qwen3.8-Flash-Next … │ https://github.com/.../job/… │
│ #2052 │ 12-15 00:35 │ Windows Build │ gpu_test / genai_accura… │ failure │ gate: genai_accuracy result is 'failure… │ https://github.com/.../job/… │
│ #2008 │ 12-14 17:51 │ Windows Build │ gpu_test / genai_accura… │ failure │ FileNotFoundError: package lib/ not fou… │ https://github.com/.../job/… │
└───────┴─────────────┴───────────────┴──────────────────────────┴─────────┴──────────────────────────────────────────┴──────────────────────────────┘

Failure analysis (from the failed job logs):

  #2052  Windows Build / gpu_test / genai_accuracy (GptHalo, ...)
    Cause: regression vs main: Qwen3.8-Flash-Next PPL_VLM +5.53% (limit +5.0%)
      | Model | Test | Perplexity | main | Delta | Samples | Time (s) | Status |
      | Qwen3.8-Flash-Next | PPL_VLM | 23.5255 | 22.2935 | +5.53% | 63/63 | 165.8 | REGRESSION |
    Link:  https://github.com/ROCm/hip-ep/actions/runs/49316590979/job/151806186981
```

If no failed check is found, the merge-group run links are shown instead.

Titles longer than 60 characters, job names longer than 50 and causes longer than 60 are
cut off with `…` in the tables (the analysis section shows them in full).

When reporting, show the script's table output to the user directly (in a code block) rather than
re-formatting it, then add a short summary.

Removal reasons come from GitHub: `failed_checks` (CI failed in the merge group),
`merge_conflict`, `manual` (a person dequeued it — their login is in parentheses),
`queue_cleared`, `branch_protection`, etc.

When reporting to the user, summarize counts (merged / removed / queued), call out
each removed PR with its reason and times — for `failed_checks` include the failed job
names, their links and the analyzed cause — and list what is still in the queue (in
queue order, #1 first).

For each failed check, give a one-line judgement based on the analysis evidence:

- **caused by the PR** — e.g. a `REGRESSION` row past the threshold, a build/compile error
  or a test assertion in code the PR touches;
- **infrastructure / environment** — e.g. missing files or packages on the runner
  (`FileNotFoundError ... package lib/ not found`), runner offline, timeouts, out of disk
  or memory, every model failing at ~0 s;
- **unclear** — say so and point to the link.

If the same check fails across several PRs, point that out (the check may be flaky or
`main` may be broken).
