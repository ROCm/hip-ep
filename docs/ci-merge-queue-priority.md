<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Merge queue priority without restarts

GitHub's "jump" puts a pull request at the front of the merge queue. With the
`ALLGREEN` grouping strategy, each entry's merge group contains every entry
ahead of it, so a jump invalidates the groups already building and testing,
and they all start over: new builds and new waits for boards.

The `mq-priority` label places the pull request right after the last entry
whose checks have started instead:

```text
before:  1 2 3 4 5 | 6 7 8      1-5 in progress, 6-8 not started (QUEUED)
label X: 1 2 3 4 5 | X 6 7 8
```

Entries 1-5 keep running. X starts as soon as one of them leaves the queue
and a build slot frees up. Entries 6-8 had not started, so moving them
discards no work. X still merges after 1-5: it is the next entry, not the
first.

## Using it

A repository maintainer or admin adds the `mq-priority` label to an approved
pull request whose required checks pass; it does not have to be in the
merge queue yet. The `Merge Queue Priority` workflow then:

1. Checks that whoever added the label is a maintainer or admin.
2. Adds the pull request to the back of the queue if it is not there yet.
   If GitHub does not accept it, nothing else changes.
3. Removes every other entry that has not started from the queue and adds
   them back in their original order, behind the pull request.
4. Removes the label and comments on the pull request with the result.

When the pull request is already being tested, or is already the first entry
that has not started, the workflow only comments. If an entry cannot be added
back, for example because its branch changed, the workflow comments on that
pull request asking to add it again.

If moving the waiting entries fails partway, the workflow reads the merge
queue again and adds back, in their original order, every entry it tried to
remove that is no longer queued. This includes an entry whose removal took
effect even though GitHub's response was lost. It then removes the label and
comments with the error and any entry it could not add back.

The label is the request. Requests run one at a time, and each run handles
every open pull request that still has the label, oldest request first. A
request whose run failed or was cancelled keeps its label and is handled by
the next run. For this, the workflow also runs every 30 minutes and can be
started manually. The moved pull requests show a removal from and a return
to the merge queue in their timelines, with the GitHub App as the actor.

## Setup

The workflow changes the queue as the board queue's GitHub App (see
[ci-board-queue.md](ci-board-queue.md)): a merge group created with the
workflow's `GITHUB_TOKEN` would not trigger any workflow. In addition to the
board queue's permissions, the App needs **Merge queues: read and write** and
**Pull requests: read and write** (label and comments). Create the
`mq-priority` label in the repository once. The workflow does not run until
the repository variable `BOARD_QUEUE_APP_CLIENT_ID` is set.

## Limitations

- GitHub's own "jump" stays available and still restarts the entries in
  progress; use the label instead.
- An entry that starts between the workflow reading the queue and moving the
  entries is moved too, and its just-started checks are discarded.
- A pull request added to the queue by someone else while the workflow runs
  can end up between the moved entries.
