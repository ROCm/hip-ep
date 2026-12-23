<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Guidelines for generic compiler passes

Keep compiler passes generic wherever possible. Use explicit IR information
and shared analyses. Keep frontend-specific assumptions and backend-specific
policy out of generic pass logic.

## Submitting a generic transform change

The `generic-transform-review` check covers every file under
`lib/Dialect/Hip/Transforms/` and `include/hip/Dialect/Hip/Transforms/`,
including pipeline ordering, shared analyses, deletions and renames.

1. **Describe the problem in a [GitHub issue](https://github.com/ROCm/hip-ep/issues)
   before opening the PR**, including a draft. Use an existing issue if it
   already covers the problem; otherwise open one. Identify the affected pass,
   explain the current and expected behavior, and give a small IR example or
   reproduction where possible. Explain why the change belongs in a generic
   pass rather than a frontend conversion.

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
   one reviewer must be a compiler maintainer listed for the two generic
   transform directories in [CODEOWNERS](.github/CODEOWNERS) on `main`.
   If you are a maintainer, another maintainer must approve. GitHub applies
   any more specific file ownership rules separately.

Frontend conversion alone (for example, `OnnxToHip` or `GgmlToHip`) follows
the [standard review process](CONTRIBUTING.md#review-process). A PR that also
changes a generic transform must meet all three requirements above.

**Example:** [Issue #2216](https://github.com/ROCm/hip-ep/issues/2216)
uses a small IR example to show how an outlined branch can overwrite a
buffer its caller still needs. [PR #2234](https://github.com/ROCm/hip-ep/pull/2234)
links back to the issue and shows the IR before and after the transform:
assigning the branch a different pool ID preserves the caller's value.

## 1. Use IR semantics, not frontend or backend assumptions

A generic pass bases its decisions on the semantics and analyses of the IR it
operates on, not on frontend-specific assumptions or backend-specific policy.

Use operation semantics, types, attributes, interfaces, and analysis results.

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

Generic passes should reason from IR semantics and contracts expressed through
types, attributes, interfaces, and analyses. Do not introduce frontend- or
backend-specific decisions into generic passes merely by putting them behind
an interface.

Frontend conversion must express the required source semantics in the IR.
Generic passes should not need to know which framework or exporter produced it.

A backend pass makes decisions about target execution, memory placement, or
runtime behavior and may use backend contracts. Any constraints needed by
later generic passes must be represented in the IR. A pass's name or source
directory does not determine whether it is generic.

For example, a buffer-reuse pass should reason about aliasing, lifetimes, and
execution dependencies represented in the IR. Backend passes must preserve
those guarantees when choosing memory placement and implementing
synchronization.

## 3. Keep operation rules with the operation

- Keep shape rules in the operation's inference or reification implementation.
- Describe aliasing and memory effects through interfaces.
- Let generic passes query these interfaces instead of repeating operation rules.

Operation-specific canonicalization and lowering patterns are valid. Their
rules should not be copied into generic passes.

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
