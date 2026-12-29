<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# CI board queue

GitHub gives queued jobs no order or priority on self-hosted runners. A
runner that becomes free takes any queued job whose labels it matches, so
neither the merge queue order nor the time a job reached board testing
decides which job runs next. The board queue makes that decision for every
board pool from one ranking.

## Ranking

A waiting board job is ranked by its workflow run:

1. Jobs of a merge-queue run come before all other jobs, ordered by the run's
   current position in the merge queue. With the `ALLGREEN` grouping
   strategy, a later queue entry cannot merge before the entries ahead of it
   pass, so they are tested first.
2. Jobs of any other run (pull request, push, manual) follow, ordered by the
   time the run's first board job became ready.
3. Jobs of the same run follow the time each job became ready.

The rank belongs to the run, so a run holds the same place in every pool it
uses. A merge-group run whose PR and head commit no longer match a queue
entry belongs to a superseded group and is ranked like a pull-request run.

When a board becomes free, it goes to the highest-ranked waiting job of its
pool. A board is never held for a job that is not ready yet: while queue
entry A is still building, entry B may use a free board, and A takes the next
board that becomes free. A running job is never preempted.

## How a job is routed

With the repository variable `BOARD_QUEUE_ENABLED` set to `true` and a
healthy dispatcher (see [When the dispatcher stops](#when-the-dispatcher-stops)),
each board job runs on a request label of the form

```text
hipboard-<pool>-<run_id>-<run_attempt>-<job>
```

No runner carries that label, so the job waits until the dispatcher adds the
label to the runner it chose. The label on the runner is the claim: once the
job has finished, the dispatcher removes it, and the runner becomes free
again. A claim on a runner that went offline is removed too, so the job is
dispatched to another runner.

| Component | Path |
|---|---|
| Pools: pool name -> runner labels whose runners belong to it | `.github/board_queue/pools.json` |
| Ranking and dispatch decisions, no GitHub access | `.github/board_queue/scheduler.py` |
| GitHub polling and runner label changes | `.github/board_queue/dispatcher.py` |
| Dispatcher workflow | `.github/workflows/board-queue.yml` |
| Fallback when the dispatcher stops | `.github/board_queue/fallback.py` |
| Route check before board jobs are created | `.github/workflows/board-route.yml` |
| GitHub API access | `.github/board_queue/github_client.py` |
| Unit tests | `.github/board_queue/test_*.py` |

The dispatcher keeps no state of its own. Every cycle (30 seconds) it reads
the runners, the active workflow runs and their jobs, and the merge queue,
then releases finished claims and assigns free runners. A restarted
dispatcher continues from the labels on the runners. The `Board Queue`
workflow runs it for 50 minutes, the lifetime of its GitHub App installation
token; the schedule starts the next dispatcher, which waits in the
workflow's concurrency group, so one dispatcher is active at a time.

## Board jobs and pools

| Job | Pool |
|---|---|
| `gpu_test / gpu_suites` | `StrixHalo` |
| `gpu_test / vlm_benchmark` | `StrixHalo` |
| `kernel_ut / run` | `StrixHalo` |
| `gpu_test / genai_accuracy`, `Strix` leg | `Strix` |
| `gpu_test / genai_accuracy`, `GptHalo` leg | `GptHalo` |
| `rmt_test / performance` | `Strix` |

The `StrixHalo` pool includes the runner labeled `StrixHalo-MQ`, and the
`Strix` pool the runner labeled `Strix-MQ`, so the runners of a pool must
have the same models staged.

A pull request labelled `ci-priority` keeps its reserved `-PQ` runners:
its `gpu_suites`, `vlm_benchmark` and `kernel_ut / run` jobs bypass the queue
on `StrixHalo-PQ`, and its Strix accuracy leg and RMT performance job on
`Strix-PQ`. Those runners are not part of any pool. Its `GptHalo` leg uses
the queue like any other run.

To add a board type, add a pool to `pools.json` with the labels of its
runners. To add a board job, give it a `runs-on` request label as the jobs
above do, with the pool name and a job name that is unique within the run.
Pool names are alphanumeric.

## When the dispatcher stops

If the dispatcher's credentials expire or are revoked, only the queue stops;
board jobs fall back to their runner labels, as without the queue. This
fallback uses the workflow's own `GITHUB_TOKEN`, never the dispatcher's
credentials.

- The dispatcher exits as soon as GitHub rejects its credentials (401, or a
  403 that is not a rate limit), which fails the `Board Queue` run.
- `board-route.yml` runs right before the board jobs are created:
  `windows-build.yml` calls it after `build_real` (`board_route`) and after
  `build_rmt` (`board_route_rmt`). It routes them through the queue only when the newest
  dispatcher is running, or finished successfully within the last
  20 minutes; on any error it does not route them. It passes the run
  attempt it approved to the board jobs, which use their request label only
  in that attempt.
- After a failed dispatcher, the `Board Queue` workflow re-runs the board
  jobs already waiting on request labels: it cancels each such run and
  re-runs its cancelled jobs, which get a new run attempt and so use their
  runner labels. A run that still has a job running is left for a later
  pass, so no job that has started is stopped: finished jobs such as the
  build keep their results, and only jobs that never ran are re-run. A
  merge-group run cannot be re-run, because cancelling it
  removes its PR from the merge queue. Only the stuck entry nearest the
  head of the queue is cancelled, and its PR gets a comment asking to add it
  again; GitHub then rebuilds the entries behind it, which no longer use the
  queue. Runs of superseded merge groups are cancelled. Every scheduled
  `Board Queue` run repeats this while the credentials stay invalid.

Restoring valid credentials brings the queue back for runs created from then
on. A manual re-run of a single job also bypasses the queue, because it has
a new run attempt.

## Enabling and disabling

1. Have an organization owner create a GitHub App owned by the organization
   with the repository permissions **Administration: read and write**
   (runner labels), **Actions: read**, **Contents: read** and
   **Pull requests: read**, no webhook, installed only on this repository.
   Set the repository variable `BOARD_QUEUE_APP_CLIENT_ID` to its client ID
   and the repository secret `BOARD_QUEUE_APP_PRIVATE_KEY` to its private
   key. The `Board Queue` workflow does not run until the variable is set.
   The same App also serves the `mq-priority` label, which needs more
   permissions; see [ci-merge-queue-priority.md](ci-merge-queue-priority.md).
2. Let the `Board Queue` workflow run. Until step 3, no job uses a request
   label; the log lists the waiting board jobs in queue order and the runner
   each one would get. A manual run with `dry_run` reports without changing
   labels and runs a single cycle.
3. Set the repository variable `BOARD_QUEUE_ENABLED` to `true`. Runs started
   afterwards use request labels.

To disable, remove the variable or set it to another value. Jobs already
waiting on a request label still need the dispatcher, so keep it running
until they have started.

## Limitations

- A routed job waits while the dispatcher is between runs or restarting
  after a transient failure. If no dispatcher starts, the job is re-run
  without the queue only after a `Board Queue` run fails; a dispatcher that
  is not scheduled at all, for example during a GitHub Actions outage,
  leaves it waiting.
- A job that targets a pool label directly, such as one from an older
  workflow version, bypasses the queue and can take a free runner.
- A job starts up to one dispatcher cycle after its runner becomes free.
