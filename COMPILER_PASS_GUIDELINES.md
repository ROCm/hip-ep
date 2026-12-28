<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Guidelines for generic compiler analyses and transformation passes

Generic compiler analyses and transformation passes are frontend- and
backend-agnostic. They rely on IR semantics, explicit contracts, and shared
analyses rather than assumptions about a particular frontend, backend, or
hardware target. Analyses compute facts about the IR without changing it.
Transformation passes use those facts to rewrite the IR.

## Submitting a generic compiler pass change

The `generic-transform-review` check is path-based. It covers every file under
`lib/Dialect/Hip/Transforms/` and `include/hip/Dialect/Hip/Transforms/`,
including shared analyses, pipeline ordering, and backend-specific passes
in those directories. Deletions and renames also count.

1. **Describe the problem in a [GitHub issue](https://github.com/ROCm/hip-ep/issues)
   before opening the PR**, including a draft. Use an existing issue if it
   already covers the problem; otherwise open one. Identify the affected
   analysis or pass, explain the current and expected behavior, and give a
   small IR example or reproduction where possible. For a generic compiler
   pass change, explain why the fix belongs there rather than in a frontend
   conversion or backend-specific pass.

   Opening an issue gives compiler maintainers early visibility into the
   problem and a chance to assess its broader impact.

   - For non-trivial changes, assign the issue to a compiler maintainer so
     they can investigate, propose a solution, or implement the fix.
   - If the fix is straightforward, you can implement it yourself as soon
     as the issue exists.

2. **Link the issue in the PR description** using `#123` or the full
   `https://github.com/ROCm/hip-ep/issues/123` URL. The check verifies a
   nonempty issue description and creation date. Reviewers verify that the
   issue describes the problem this PR addresses.
3. **Obtain approvals from at least two distinct human reviewers** before
   entering the merge queue. Both need write access and must approve the
   current commit, so request review again after pushing changes. At least
   one reviewer must be a compiler maintainer listed for both directories
   in [CODEOWNERS](.github/CODEOWNERS) on `main`.
   If you are a maintainer, another maintainer must approve. GitHub applies
   any more specific file ownership rules separately.

Frontend conversion alone (for example, `OnnxToHip` or `GgmlToHip`) follows
the [standard review process](CONTRIBUTING.md#review-process). A PR that also
changes either directory must meet all three requirements above.

**Example:** [Issue #2216](https://github.com/ROCm/hip-ep/issues/2216)
uses a small IR example to show how an outlined branch can overwrite a
buffer its caller still needs. [PR #2234](https://github.com/ROCm/hip-ep/pull/2234)
links back to the issue and shows the IR before and after the pass:
assigning the branch a different pool ID preserves the caller's value.

## 1. Use IR semantics, not frontend or backend assumptions

Base decisions on operation semantics, types, attributes, interfaces, and
analysis results.

Do not assume that:

- `memref.load` or `memref.store` always runs on the host.
- A buffer is host-accessible.
- A compute operation always runs on a GPU.
- CPU execution is always synchronous or GPU execution is always asynchronous.
- An earlier operation has finished using a buffer.
- A pattern observed in one model applies to all models.

Check the required facts through an explicit contract or analysis.

## 2. Separate generic algorithms from frontend and backend logic

Keep each pass focused on one job. Reuse existing passes, analyses, and
interfaces. Prefer standard MLIR support before adding project-specific logic.

Generic compiler passes should reason from IR semantics and contracts
expressed through types, attributes, interfaces, and analyses. Hiding a
frontend- or backend-specific decision behind an interface does not make
it generic.

Frontend conversion must express the required source semantics in the IR.
Generic compiler passes should not need to know which framework or exporter
produced it.

A backend pass makes decisions about target execution, memory placement, or
runtime behavior and may use backend contracts. Any constraints needed by
later generic compiler passes must be represented in the IR. A pass's name
or source directory does not determine whether it is generic.

For example, a buffer-reuse pass should reason about aliasing, lifetimes, and
execution dependencies represented in the IR. Backend passes must preserve
those guarantees when choosing memory placement and implementing
synchronization.

## 3. Keep operation rules with the operation

- Keep shape rules in the operation's inference or reification implementation.
- Describe aliasing and memory effects through interfaces.
- Let generic compiler passes query these interfaces instead of repeating
  operation rules.

Operation-specific canonicalization and lowering patterns are valid. Their
rules should not be copied into generic compiler passes.

## 4. Fix the issue at the layer that owns it

Fix missing information or incorrect behavior in the layer that owns it. Use
consistent IR contracts across affected passes.

Later passes must preserve correctness guarantees. For example, pooling must
preserve a buffer-reuse restriction.

Document required pass ordering in the
[pipeline pass menu](docs/pipeline_pass_menu.md) and test it when correctness
depends on it. Do not rely on accidental ordering or optional canonicalization
for correctness.

Apply a rewrite only when operation semantics, interface contracts, or
analysis results establish that it is safe. If the required facts are missing,
skip an optional rewrite. Report a diagnostic if a required transformation
cannot proceed safely.

A rewrite pattern or reifier that reports failure must leave the input IR
unchanged.

## 5. Test the general rule

Include tests for:

- Cases where the transformation applies.
- Cases where it must not apply.
- Relevant aliases and views.
- Interactions with later passes.

Use small IR examples to test the rule. For non-obvious rewrites, include a
minimal Before/After IR example in the implementation and keep it updated.
Keep examples and comments focused on IR patterns and invariants, not the
model that exposed the issue. A successful run of one model does not prove
that a transformation is correct in general.

## Questions for code review

- Does the decision follow IR semantics, or depend on frontend assumptions or
  backend policy?
- Can an existing IR interface or analysis provide the required facts?
- Would another frontend or target require changes to the generic algorithm?
- Do later passes preserve the same guarantees?

## References

- [LLVM Coding Standards](https://llvm.org/docs/CodingStandards.html)
- [MLIR Interfaces](https://mlir.llvm.org/docs/Interfaces/)
- [MLIR Canonicalization](https://mlir.llvm.org/docs/Canonicalization/)
