<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Merge queue history

Follow the **merge-queue-history** project skill (`.cursor/skills/merge-queue-history/SKILL.md` in this workspace).

1. Run the script yourself from the workspace root. Do not only print the command.
2. Map the request onto flags: `-n N` for the last N enqueues (default 20), `--status removed` / `--status queued`, `--user` with the current `gh` login for "my PRs", `--repo` when the user names another repository.
3. Show the script's tables in a code block, then summarize: counts of merged / removed / still queued, each removed PR with its reason and times, and for `failed_checks` the failed job, link, and whether the cause looks like the PR, the runner environment, or unclear.

```powershell
python .cursor/skills/merge-queue-history/scripts/merge_queue_history.py
```
