<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Pull request review checklist

This checklist defines what a thorough review of a hip-ep pull request answers.
Human reviewers use it directly. GitHub Copilot code review cannot follow links,
so it reads a condensed copy in `.github/copilot-instructions.md`. The design is
in `docs/pr_ai_review.md`, added by PR 3/5 of this series. When this file changes,
update that copy in the same change.

A human review reports each section below, even when the answer is that nothing
was found. A review that stays silent on a section is incomplete, because the
reader cannot tell "checked, clean" from "not checked". Copilot comments inline
on the diff and does not follow this structure, so a human still answers every
section.

Every finding cites a concrete `file:line` that can be verified against the
diff. A finding without a verifiable location is a question for the author, not
a finding.

## Functional risk

Say whether live results, control flow, fallback behavior, or the compiled body
can change. Name the narrow cases that can still break. Separate an intentional
bugfix from a behavior change.

## Architecture impact

Say whether the change touches pipeline order, dialect or ABI, runtime,
allocators, or artifact format. A local deletion or a tighter contract is not an
architecture change. Say which layers stay the same.

Layer responsibilities:

- The compiler validates only what the IR needs to be well-formed: dtype, rank,
  static shape consistency, operand pairing, and ONNX spec rules. It must not
  duplicate the runtime's implementation coverage (which parameter combinations
  a kernel supports). A new runtime-unsupported case belongs in the runtime, so
  a future fix changes only the runtime module.
- A converter may refuse an input the HIP op cannot express (no attribute or
  operand exists for it, for example `softcap` or quantization scales on an op
  that has neither). That is an IR-expressibility gate, not drift. A converter
  that refuses something the op can express only because the runtime kernel
  lacks it is drift. Flag it and say whether the PR extends or fixes it.
- A runtime-unsupported case must surface as an error the caller reads:
  `hipdnn_ep_state_set_error_flag` with a named code, or an equivalent channel
  that makes `Run` fail. A bare `return -1` or an `fprintf` that the generated
  code ignores is a silent failure. Check every new failure path in the runtime
  wrappers and kernels, and state whether the failure fails `Run`. Many existing
  wrappers already return `-1` with only an `fprintf`, and some converters
  already pass runtime-unsupported features through. A PR that follows that
  pattern reports a pre-existing repository-wide gap, not a new defect; do not
  block on it. Block only when the PR makes it worse, for example by dropping an
  existing error flag or log. Note a missing stderr log as a non-blocking gap.
- Changing the runtime's behavior for an existing artifact requires cache
  invalidation. Check whether the change alters the wrapper ABI or the compiled
  artifact, and whether the compiled-model cache key covers that change.

## Security

Say whether the diff adds attack surface (parsing, file or network IO, memory
operations driven by model or user input) or removes a crash or denial-of-service
path. New tests count only if they read external input or open a new trust
boundary.

## Merge to latest main

Check whether the PR still compiles and passes tests after merging the latest
`main`, not only against its own base. Do this even when the PR is textually
mergeable or its CI is green on an older base.

- Compare the PR base with the current `main` head. If the PR is behind,
  simulate the merge (for example `git merge-tree --write-tree` against the
  current `origin/main`) and report any textual conflicts.
- For clean merges, check whether the PR's changed symbols, assembly syntax, ABI
  signatures, or test CHECK lines still match what `main` now emits. Changes that
  conflict semantically (for example an old operator syntax in a new test) count
  as failures even without a textual conflict.
- Check the latest `main` CI. If `main` is already red on a file this PR touches,
  say so and name the failing test, because the PR cannot be verified green until
  `main` is fixed or the PR is rebased.
- Report whether the PR's CI ran on its current head and whether it covers the
  post-merge state. Green CI on an old base does not prove the merged result
  compiles.
- If the merge cannot be simulated, say so and list what was not checked. Do not
  report a PR as safe to merge on this point without evidence.

A workflow posts these facts as a comment, computed by a script rather than
inferred by a model. The design is in `docs/pr_ai_review.md` (added by PR 3/5).

## Problem and root cause

State the problem the PR solves in one or two sentences, in terms of the observed
failure or missing capability (what wrong result, crash, fallback, or unsupported
input). Do not restate the PR title or the PR's own motivation without checking it
against the code.

Then judge whether the fix is fundamental:

- Name the structural cause the fix sits on (for example an implicit contract
  carried by tensor shapes, duplicated positional ABI signatures, a missing
  verifier, a missing lowering rule, or an ordering assumption between passes).
- Say whether the PR removes that cause or only handles the instance it targets.
  A patch that adds one more parameter, branch, or special case to an existing
  pattern is a symptom fix even if it is correct. Say so explicitly.
- Name at least one alternative at the level of the cause when it exists (for
  example making a derived value an explicit attribute, a single config struct
  instead of positional arguments, decomposing into existing ops, or handling the
  case in one shared helper). Say what each costs, and do not recommend an
  alternative that was not checked against the code.
- Check whether the same class of bug already occurred elsewhere in the repo or in
  recent PRs. Cite the earlier occurrence when it exists.
- Separate "correct and acceptable for this PR" from "fundamental fix". A PR can be
  correct and mergeable while still not being the root fix. Report both verdicts.
- Do not treat existing reasoning in the PR body, prior review comments, or a
  previous review as evidence that the fix is the root fix.
