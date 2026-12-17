#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The review checklist has one copy, in .github/copilot-instructions.md.

docs/pr_review_checklist.md only points there. Copilot cannot follow links, so
a section that is missing from the instructions is a section Copilot never checks.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKLIST = ROOT / "docs" / "pr_review_checklist.md"
INSTRUCTIONS = ROOT / ".github" / "copilot-instructions.md"

SECTION = re.compile(r"^## (.+)$", re.MULTILINE)

REQUIRED = {
    "Functional risk",
    "Architecture impact",
    "Security",
    "Merge to latest main",
    "Problem and root cause",
}


def test_required_sections_live_only_in_copilot_instructions():
    instructions = set(SECTION.findall(INSTRUCTIONS.read_text(encoding="utf-8")))
    checklist = CHECKLIST.read_text(encoding="utf-8")
    assert REQUIRED <= instructions
    assert not SECTION.findall(checklist)
    assert ".github/copilot-instructions.md" in checklist


def test_copilot_instructions_stay_under_the_size_guidance():
    # GitHub recommends keeping one instruction file to about 1,000 lines.
    lines = INSTRUCTIONS.read_text(encoding="utf-8").count("\n")
    assert lines < 1000
