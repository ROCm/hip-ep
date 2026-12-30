<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Contributing to hip-ep

Thank you for contributing to hip-ep. We welcome improvements to the compiler, runtime, tests, documentation, and developer tooling. This guide explains how to prepare a change that is easy to review and safe to merge.

hip-ep follows the LLVM project's guidance on:

- [Incremental development](https://llvm.org/docs/DeveloperPolicy.html#incremental-development)
- [AI tool use](https://llvm.org/docs/AIToolPolicy.html)

The sections below describe the project-specific workflow.

## Before you start

- Search [existing issues](https://github.com/ROCm/hip-ep/issues) before opening a new one.
- For a bug, include a minimal reproduction, relevant logs, platform details, and expected versus actual behavior.
- Coordinate substantial work in a GitHub issue or discussion before implementation. This helps contributors avoid duplicate work and gives maintainers a chance to provide early design feedback.
- Changes to public compiler/runtime ABIs, dialect semantics, artifact formats, or pipeline architecture should have a documented design discussion before implementation begins.
- For compiler changes, read the [guidelines for generic compiler analyses and transformation passes](COMPILER_PASS_GUIDELINES.md). For any [generic compiler pass change](COMPILER_PASS_GUIDELINES.md#submitting-a-generic-compiler-pass-change), describe the problem in a GitHub issue before opening even a draft PR.
- For kernel unit tests, read the [kernel unit-test leaf guidelines](lib/Runtime/Kernels/unit_test/GUIDELINES.md).
- Use the [Windows quick start](docs/quick_start.md) or [Linux quick start](docs/quick_start_linux.md) to prepare a development environment.

## Develop and validate

Keep each change focused on one purpose. Add or update tests at the layer where the behavior is implemented:

- LIT tests for MLIR transformations and lowerings;
- runtime unit tests for GPU-independent ABI and contract logic;
- numeric tests for per-operation GPU-versus-CPU correctness;
- E2E or model tests for full compiler/runtime behavior.

See [test/README.md](test/README.md) for test commands and suite-specific guides.

Update documentation in the same PR when behavior, interfaces, pass ordering, configuration, or architecture changes.

Run the repository checks before requesting review:

```bash
pre-commit run --all-files
```

Do not skip existing pre-commit hooks unless a reviewer explicitly approves it.

## Keep changes focused

Small, focused PRs are easier to review, test, revert, and backport.

- PRs over **1,000 changed lines** or **20 files** are automatically labeled `large-pr`. This is a reviewer signal, not a merge block.
- PRs over **2,000 changed lines** or **30 files** should link a design discussion established before implementation.
- A larger PR should explain why the change cannot be split into independently useful and reviewable steps.

A typical compiler/runtime feature can often be divided into:

1. behavior-preserving helpers or API preparation;
2. the smallest useful end-to-end implementation, optionally behind a flag;
3. caller migration and enablement;
4. cleanup of the old path after the new path is proven.

If you are unsure how to divide a change, ask in an issue before investing in the full implementation.

Maintainers may ask for a PR to be reduced or split when its review cost is disproportionate to the benefit of merging it. This is feedback on the shape of the change, not on the contributor.

## Pull requests

Push your work to a branch whose name starts with one of the prefixes `feat/`, `fix/`, `perf/`, `docs/`, `ci/`, `test/`, `release/`, `pr/`, `users/`, or `gpuep/` (for example `fix/conv-padding`). A repository rule rejects other branch names.

Target the repository's default branch and use a draft PR while the change is still under development. Mark it ready and request review when:

- the implementation is complete for the stated scope;
- relevant tests pass;
- documentation is current;
- the description accurately reflects the diff;
- known limitations and follow-ups are documented.

Link the relevant issue or design discussion when the change required prior coordination.

The [pull-request template](.github/pull_request_template.md) asks for:

| Section | What to include |
|---|---|
| Summary | Always: what changed and its user- or developer-visible effect |
| Related issue or design | Generic compiler pass changes must link the prior GitHub issue. For other changes, link the issue or discussion if applicable. |
| Why | The problem and design rationale when the choice is not obvious |
| What | Concrete implementation details for non-trivial changes |
| Test plan | What was run and the result, or why testing was not needed |
| Notes for reviewers | Optional: known limitations, follow-ups, important assumptions, or ordering constraints |

Keep the description proportional to the change. A small documentation or mechanical fix may need only a Summary and Test plan. A compiler/runtime design change usually benefits from all sections. Write the title and description so they remain useful in the project history after the PR is merged.

Compiler changes may include a concise before/after IR walkthrough. Performance-sensitive changes should state the hardware, workload, build configuration, and measurement method.

PR descriptions may be prepared with tooling, but the contributor must review them for accuracy and own every claim.

Reviewers are assigned through [CODEOWNERS](.github/CODEOWNERS) where ownership is configured. After addressing feedback, re-request review so the updated PR returns to reviewer queues.

## AI-assisted contributions

AI tools are welcome as development aids. The contributor remains the author and is accountable for the submitted code and text.

When using AI tools:

- review and understand all generated content before requesting human review;
- validate the result with appropriate tests;
- be prepared to explain every design decision without delegating the discussion back to the tool;
- disclose substantial AI assistance in the PR description, including what was assisted and how it was validated;
- use the commit trailers below for AI-assisted commits.

Automated review output is advisory. Two kinds are in scope:

- **Repository-enabled first-round review.** GitHub Copilot code review may comment on pull requests, and a workflow may post one comment of script-computed merge-state facts. Both are described in [Automated first-round review](#automated-first-round-review). Neither approves, requests changes, or blocks merging, and neither replaces human review.
- **Review tools run privately by a reviewer.** Comments or verdicts from these tools must be reviewed and approved by a human before they are posted under that person's name. Do not send repository code to an external model service other than GitHub Copilot for review without maintainer approval.

## Automated first-round review

Every pull request that is ready for review gets a first-round review from GitHub Copilot code review, using the repository's [Copilot instructions](.github/copilot-instructions.md), which are the only copy of the PR review checklist. A workflow also posts one comment of merge-state facts.

Copilot reviews a pull request once, when it is opened as ready for review or marked ready. New pushes, including rebases and merges of `main`, do not trigger another review. When you want Copilot to look at the updated diff, re-request a review from Copilot in the pull request's **Reviewers** list. Re-request after a substantive change, not after a rebase or a `main` merge that does not change the PR's own diff.

For stacked pull requests, keep the PRs above the one under review as drafts. Drafts are not reviewed, so a rebase of the stack does not produce a review per PR. Mark each PR ready when it is next to be reviewed.


- Copilot's comments are a first pass for the author and human reviewers. Copilot may comment, but it must not approve. Only a human reviewer approves a pull request. Copilot's comments are not a change request or a required check, and they cannot merge or block a PR.
- Copilot can be wrong. Verify each comment against the code before acting on it.
- Merge-state facts (behind-main, merge conflicts, CI on the PR head) are computed by a script, not by a model.
- The facts workflow reads the diff as data and never builds or runs PR code. It uses only the job token and no model API key.
- Which branch Copilot reads its instructions from (the PR head or the base) is not confirmed yet, so do not assume that a PR changing them is reviewed under the changed version.
- Disagree with a comment by replying in the thread. Human reviewers decide.

## Commit message trailers

For an AI-assisted commit, add these trailers after a blank line:

```text
Co-Authored-By: <tool or model> <email>
Made-with: <tool name>
```

Use the model or tool that actually contributed to the change, and preserve the capitalization `Co-Authored-By`. For human collaborators, use the standard `Co-Authored-By` trailer for each collaborator.

If a pushed commit is missing attribution, do not rewrite reviewed history solely to add it. Add correct attribution to subsequent commits and note the omission in the PR when appropriate.

## Review process

The standard minimum is **one human approval**, including for frontend-only conversion changes. Existing [CODEOWNERS](.github/CODEOWNERS) requirements still apply.

PRs covered by the [generic compiler pass review policy](COMPILER_PASS_GUIDELINES.md#submitting-a-generic-compiler-pass-change) require **at least two distinct human reviewers to approve**, including a compiler maintainer listed for both HIP `Transforms/` directories in [CODEOWNERS](.github/CODEOWNERS). This applies even when the author is a maintainer. Before adding the PR to the merge queue, verify the linked issue and approvals.

Work with reviewers to resolve correctness, design, testing, documentation, and maintainability concerns. Address each review thread or explain why no change is needed.

Maintainers may request additional tests, documentation, a smaller scope, or a design discussion before approving a change. Keep the conversation focused on the code, its behavior, and the evidence needed to merge it safely.

## Merging

The default branch is protected by a merge queue. Once a PR is approved and its required checks pass, select **Merge when ready** to add it to the queue instead of merging directly. The queue squash-merges the PR after the required checks pass again on a temporary `gh-readonly-queue/<base>/pr-<number>-<sha>` branch that combines the PR with the current default branch and any PRs ahead of it in the queue. If those checks fail, the PR is removed from the queue; update it and add it again.

For native GitHub stacked PRs rooted at `main`, `generic-transform-review` and `approval-current` evaluate every layer of the stack so approved stacked PRs can be enqueued together (ordered bottom-up, each still requiring its own approvals, passing checks, and linear history). Use GitHub's **Rebase stack** button to update the stack, but obtain fresh approvals when existing reviews still reference commits removed by the rebase. Unstacked chains created only by setting base branches are not evaluated until retargeted to `main`.

An approval survives a merge of `main` into the PR, including one that resolves conflicts, as long as the resolution changes only documentation or comments. Any other new commit, a conflict resolution that changes code, or a rebase dismisses it, and the PR needs a new approval. The required `approval-current` check enforces this; see [tools/pr-review/README.md](tools/pr-review/README.md#keep-approvals-across-merges-of-main). Generic compiler pass PRs (`Transforms/`) are an exception: `generic-transform-review` still requires approvals on the current PR head. A PR that only falls behind `main` does not need updating: the queue tests it against the current `main`.

Workflows that report a required status check must trigger on the `merge_group` event as well as `pull_request`; otherwise the queue waits on a check that never runs.

The required check `gpu_test / test` stands for the whole GPU test workflow: it passes only when `gpu_suites`, `vlm_benchmark`, `perf_summary` and `genai_accuracy_gate` all passed, so a TTFT / TPS regression against main or a failed VLM benchmark also removes the PR from the queue.

A PR from a fork runs on the self-hosted GPU runners only when its author has write access to this repository, as ROCm members do. For any other fork PR, the GPU suites, kernel unit tests and RMT performance test are skipped and `gpu_test / test` passes without them; the hosted builds and CPU tests still run. The merge queue does not make this distinction: it runs the GPU suites and kernel unit tests that the diff needs on the self-hosted runners, so review an external PR fully before queueing it. A PR can change its own workflow files, so also review them before approving a workflow run for an external contributor.

GPU test results are posted as PR comments only for branches of this repository. A fork PR's token cannot comment, so read its results in the job summaries of the `Windows Build` run.

## Priority GPU runner

GitHub has no job priority for self-hosted runners. A maintainer can label an urgent PR `ci-priority` to use reserved runners:

- `gpu_suites`, `vlm_benchmark` and `kernel_ut / run` use `StrixHalo-PQ` for priority PRs and `StrixHalo-MQ` for merge groups.
- The `Strix` leg of `genai_accuracy` is temporarily paused. When restored, it will use `Strix-PQ` for priority PRs and `Strix-MQ` for merge groups. The `GptHalo` leg stays on `GptHalo`.
- `rmt_test / performance` uses `Strix-PQ` for priority PRs that change RMT inputs. The label does not override the RMT change filter or enable measurements in merge groups.

Register each reserved runner with its dedicated label instead of the shared one so ordinary jobs cannot occupy it. Stage the same models as on the corresponding shared runners, including RMT models on `Strix-PQ`. Jobs wait if no runner with the requested label is online.

- Adding the label starts a new `Windows Build` run and cancels the PR's older one, so a PR stuck in the shared queue moves to the reserved runner. Any other label shows a `Windows Build` run with every job skipped; it builds nothing and cancels nothing.
- Removing the label does not cancel or move the current run. Push a new commit after removing it to return to the shared `Strix` and `StrixHalo` queues.
- Use the label only for work that cannot wait. Each reserved runner serves one job at a time, so a PR with the label queues behind other labelled PRs.
- The labelled PR's Windows real, mock and RMT builds run on the self-hosted `Windows-Build` runner instead of a GitHub-hosted one. The real and RMT builds publish `gpu-test-package` / `gpu-test-package-rmt` as a zip to Artifactory (`PHX_test_case_package/hip-ep/<run id>/<attempt>/` on `xcoartifact06.amd.com`) instead of uploading a GitHub artifact, and the GPU jobs download it from that URL (shown in the build job's summary). The `Windows-Build` runner needs `jf` on `PATH` with a server configured for that Artifactory (the default one, or the one named by the repository variable `HIPEP_JF_SERVER_ID`). The build fails when the uploaded zip cannot be downloaded anonymously. A PR from a fork still builds on the GitHub-hosted runners and uploads GitHub artifacts, because `Windows-Build` holds the Artifactory upload credentials; only its GPU jobs, when its author may use the GPU runners, move to the reserved ones.
