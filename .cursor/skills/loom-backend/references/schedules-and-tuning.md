<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Schedules, tables and tuning

`lib/Loom/Ops/MatmulPacked/Schedules/README.md` is the reference for the
shipped tables, their generator commands and their scores; read it before
retuning. Each operator keeps its schedules in its own `Ops/<Name>/Schedules`
folder (tables, target rules, sources, generator, sweep and the
`schedules.cmake` that packages them under the operator's recipe directory);
a new operator adds its own folder instead of sharing packed matmul's.

## How a kernel is chosen

1. **Built-in schedule.** The commands (`f32_default.loom`,
   `f32_rdna_prefill.loom`, `f16*.loom`) choose a kernel from M, N, K and the
   decoder's capabilities, using the templates in `packed_rdna.loom` and the
   target's overrides in `Schedules/<target>.rules.loom`.
2. **Table.** `Schedules/<target>.lut.json` overrides the built-in choice for the
   FP32 policy (`packed_matmul.f32_io.f16_operands.accum_f32.tree`) per (N, K)
   group and M range. Each range is `[lo, hi, config]` with a forward mark;
   configs name layouts (`block_pair`, `rectangle128x64`, `square32`,
   `square64`, `wide128x128`). FP16 keeps the built-in schedule.
3. **Unlisted shapes.** `Core/ScheduleForwarding.cpp` finds the nearest group
   by log-distance in N and K and applies only that group's forwarded ranges;
   everything else falls to the built-in schedule.

Most real-model shapes aren't listed, so the built-in rules decide most of
their launches. When a gap shows up on unseen shapes, check first whether
their ranges are forwarded at all. Replay the nearest-group lookup for the
shape before changing the table: on gfx1151, four of five common layer shapes
took the built-in large tile at prefill because their nearest groups' ranges
were not forwarded, and the built-in qualified the wide and 128x64 tiles only
at exact shapes. That is a rule problem, not a table problem.

## Generating a table

`regenerate.py` runs `Schedules/generator/schedule_generate.py` on the
measured sources in `Schedules/sources/` and records the command;
`Loom.ScheduleTablesUpToDate` fails when a checked-in table differs from its
regeneration. Generator options that matter:

| Option | Effect |
|---|---|
| `--epsilon`, `--band-edges` | noise thresholds per M band; an entry must beat the built-in schedule by more than its band's noise |
| `--m-rule midpoint`, `--midpoint-margin` | how a measured choice covers row counts between measured M |
| `--forward-margin`, `--forward-every` | forward a range to unlisted shapes only when its winner beat the built-in by the margin; with `--forward-every`, for every training encoding, not just one |
| `--previous`, `--previous-below B` | compare with the shipped table; keep its choices below M = B |
| `--keep` | keep the previous choice at points where diff-timing found the new one slower |
| `--measured-reach R` | end each group's last range at (1 + R) times its largest measured M; larger M use the built-in |

Lessons:

- Without a measured reach, a group's last measured choice extends to
  M = 65,536. Vocabulary-sized groups measured only at small M then ran the
  32x32 tile at prefill, at about half Vulkan's speed. Use `--measured-reach`.
- Train on several encodings that cover the kernel families (native-block,
  split-half, staged-codebook, grouped-scale and sign-column decoders). A
  table trained on Q4_K alone left other decoders on slower kernels.
- At M = 3-5, the choice between square32 and the row kernel favoured
  different formats from shape to shape; keep the previous choices there
  unless every encoding wins.

## Measuring sources (`Schedules/sweep/sweep.py`)

Stages: `plan`, `inputs`, `build` (reconfigures per forced table; restore
afterwards), `predict`, `time`, `resample`, `repeats`, `noise`, `sources`.
`sweep.py --help` and each stage's `--help` list the inputs and requirements.
The protocol: rocprofv3 kernel times, weights rotating through at least
128 MiB of copies, a warm-up of at least 200 launches and at least 0.3 s of
measured time per M, 5 samples (25 when resampled), every launch checked
against its prediction, and outputs checked against a float64 reference. Long
kernels (prefill at vocabulary-sized shapes) make holds take minutes, so plan
samples before timing and don't trim them after seeing results.

## Retune workflow

1. Sweep the training shapes and encodings, then write the sources.
2. Regenerate with the shipped table as `--previous`, the measured noise and
   the options above.
3. Census against the shipped table: changes only where intended, on the
   tuned target only.
4. Score the rule with `schedule_interpolate.py` (leave-one-shape-out) and the
   choice tests.
5. Diff-time every changed point, or a sample fixed in advance, on
   representative decoders, including untrained ones. Add `--keep` points
   where the new choice is slower in both orders and on replay.
6. Freeze, then score once on a held-out set chosen before the freeze
   (performance-validation.md). After a failure, fix with training data or
   rules, never with the held-out points, and score the next freeze on a
   fresh set.
