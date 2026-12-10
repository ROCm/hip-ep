#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Keep .github/copilot-instructions.md in step with docs/pr_review_checklist.md.

Copilot reads only the condensed instructions, so a checklist section that is
missing there is a section Copilot never checks.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKLIST = ROOT / "docs" / "pr_review_checklist.md"
INSTRUCTIONS = ROOT / ".github" / "copilot-instructions.md"

CHECKLIST_SECTION = re.compile(r"^## (.+)$", re.MULTILINE)


def _sections(text: str) -> set[str]:
    return set(CHECKLIST_SECTION.findall(text))


def test_every_checklist_section_is_in_copilot_instructions():
    checklist = _sections(CHECKLIST.read_text(encoding="utf-8"))
    instructions = _sections(INSTRUCTIONS.read_text(encoding="utf-8"))
    # The checklist's required sections; the invariants section is Copilot-only.
    required = {
        "Functional risk",
        "Architecture impact",
        "Security",
        "Merge to latest main",
        "Problem and root cause",
    }
    assert required <= checklist
    assert required <= instructions


def test_copilot_instructions_stay_under_the_size_guidance():
    # GitHub recommends keeping one instruction file to about 1,000 lines.
    lines = INSTRUCTIONS.read_text(encoding="utf-8").count("\n")
    assert lines < 1000
