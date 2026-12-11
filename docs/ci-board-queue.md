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

With the repository variable `BOARD_QUEUE_ENABLED` set to `true`, each board
job runs on a request label of the form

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
| Unit tests | `.github/board_queue/test_scheduler.py` |

The dispatcher keeps no state of its own. Every cycle (30 seconds) it reads
the runners, the active workflow runs and their jobs, and the merge queue,
then releases finished claims and assigns free runners. A restarted
dispatcher continues from the labels on the runners. The `Board Queue`
workflow runs it for 340 minutes; the schedule starts the next dispatcher,
which waits in the workflow's concurrency group, so one dispatcher is active
at a time.

## Board jobs and pools

| Job | Pool |
|---|---|
| `gpu_test / test` | `StrixHalo` |
| `gpu_test / vlm_benchmark` | `StrixHalo` |
| `kernel_ut / run` | `StrixHalo` |
| `gpu_test / genai_accuracy`, `Strix` leg | `Strix` |
| `gpu_test / genai_accuracy`, `GptHalo` leg | `GptHalo` |

The `StrixHalo` pool includes the runner labeled `StrixHalo-MQ`, so every
StrixHalo runner must have the same models staged.

To add a board type, add a pool to `pools.json` with the labels of its
runners. To add a board job, give it a `runs-on` request label as the jobs
above do, with the pool name and a job name that is unique within the run.
Pool names are alphanumeric.

## Enabling and disabling

1. Create the repository secret `BOARD_QUEUE_TOKEN`: a fine-grained token
   for this repository with **Administration: read and write** (runner
   labels), **Actions: read**, **Contents: read** and **Pull requests: read**.
2. Let the `Board Queue` workflow run. Until step 3, no job uses a request
   label; the log lists the waiting board jobs in queue order and the runner
   each one would get. A manual run with `dry_run` reports without changing
   labels.
3. Set the repository variable `BOARD_QUEUE_ENABLED` to `true`. Runs started
   afterwards use request labels.

To disable, remove the variable or set it to another value. Jobs already
waiting on a request label still need the dispatcher, so keep it running
until they have started.

## Limitations

- A routed job waits while no dispatcher is running. The merge queue check
  timeout (360 minutes) still applies.
- A job that targets a pool label directly, such as one from an older
  workflow version, bypasses the queue and can take a free runner.
- A job starts up to one dispatcher cycle after its runner becomes free.
