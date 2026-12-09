#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Produce the automated first-round review comment for a pull request.

Inputs are files: the PR diff, the script-computed facts from ``preflight.py``,
PR metadata, the checklist, and the system prompt. The only network access is
one request to an OpenAI-compatible ``chat/completions`` endpoint, configured
with ``PR_REVIEW_API_URL``, ``PR_REVIEW_API_KEY`` and ``PR_REVIEW_MODEL``.

Safety properties this script maintains:

* The diff and PR text are passed to the model as data inside delimited
  ``<untrusted_*>`` blocks. The model has no tools, so the worst a prompt
  injection can do is change the text of the comment.
* A finding is kept only if its ``file:line`` is on the new side of the diff.
  Anything else is demoted to a question for the author, so the comment never
  asserts a location nobody can verify.
* The comment never contains an approval or a merge verdict.
* The API key is read from the environment and is never printed or written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MARKER = "<!-- hip-ep-ai-review -->"
MAX_COMMENT_CHARS = 60000
DEFAULT_MAX_DIFF_CHARS = 200_000

SECTIONS: list[tuple[str, str]] = [
    ("functional_risk", "Functional risk"),
    ("architecture_impact", "Architecture impact"),
    ("security", "Security"),
    ("merge_to_latest_main", "Merge to latest main"),
    ("problem_and_root_cause", "Problem and root cause"),
]
SEVERITIES = ("blocking", "warning", "note")

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_UNTRUSTED_TAG_RE = re.compile(
    r"</?\s*(untrusted_[a-z_]+|script_facts)\s*>", re.IGNORECASE
)


@dataclass
class Finding:
    severity: str
    file: str
    line: int
    text: str


@dataclass
class SectionResult:
    summary: str = ""
    findings: list[Finding] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    missing: bool = False


@dataclass
class ReviewResult:
    sections: dict[str, SectionResult]
    demoted: int = 0
    diff_truncated: bool = False
    model: str = ""


def parse_diff_lines(diff: str) -> dict[str, set[int]]:
    """Map each file to the new-side line numbers that appear in the diff.

    Both added and context lines count: a finding about an unchanged line next to
    a change is still verifiable by the reader of the diff.
    """
    valid: dict[str, set[int]] = {}
    current: str | None = None
    new_line = 0
    in_hunk = False
    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            current = None
            in_hunk = False
            continue
        if not in_hunk and raw.startswith("+++ "):
            target = raw[4:].strip()
            current = target[2:] if target.startswith("b/") else None
            if current is not None:
                valid.setdefault(current, set())
            continue
        match = _HUNK_RE.match(raw)
        if match:
            new_line = int(match.group(1))
            in_hunk = current is not None
            continue
        if not in_hunk or current is None:
            continue
        if raw.startswith("+"):
            valid[current].add(new_line)
            new_line += 1
        elif raw.startswith("-"):
            continue
        elif raw.startswith("\\"):
            continue
        else:
            valid[current].add(new_line)
            new_line += 1
    return valid


def truncate_diff(diff: str, max_chars: int) -> tuple[str, bool]:
    """Truncate on a file boundary so every included file is complete."""
    if len(diff) <= max_chars:
        return diff, False
    parts = re.split(r"(?m)^(?=diff --git )", diff)
    kept: list[str] = []
    size = 0
    for part in parts:
        if size + len(part) > max_chars and kept:
            break
        kept.append(part)
        size += len(part)
    return "".join(kept)[:max_chars], True


def _neutralize(text: str) -> str:
    """Stop untrusted text from closing or forging the delimiter tags."""
    return _UNTRUSTED_TAG_RE.sub(
        lambda m: m.group(0).replace("<", "(").replace(">", ")"), text
    )


def build_messages(
    system_prompt: str,
    checklist: str,
    facts_md: str,
    pr_meta: dict[str, Any],
    diff: str,
) -> list[dict[str, str]]:
    meta_text = f"title: {pr_meta.get('title', '')}\nauthor: {pr_meta.get('author', '')}\n\n{pr_meta.get('body') or ''}"
    system = f"{system_prompt.strip()}\n\n# Review checklist\n\n{checklist.strip()}\n"
    user = (
        f"<script_facts>\n{facts_md.strip()}\n</script_facts>\n\n"
        f"<untrusted_pr_metadata>\n{_neutralize(meta_text)}\n</untrusted_pr_metadata>\n\n"
        f"<untrusted_diff>\n{_neutralize(diff)}\n</untrusted_diff>\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the model reply, tolerating a code fence or leading prose."""
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model reply contains no JSON object") from None
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model reply JSON is not an object")
    return value


def _clean_path(path: str) -> str:
    path = path.strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def interpret_reply(
    reply: dict[str, Any], valid_lines: dict[str, set[int]]
) -> ReviewResult:
    """Validate the model's JSON and demote unverifiable findings to questions."""
    raw_sections = reply.get("sections")
    if not isinstance(raw_sections, dict):
        raise ValueError("model reply has no 'sections' object")
    result = ReviewResult(sections={})
    for key, _title in SECTIONS:
        raw = raw_sections.get(key)
        if not isinstance(raw, dict):
            result.sections[key] = SectionResult(missing=True)
            continue
        section = SectionResult(summary=str(raw.get("summary", "")).strip())
        for question in raw.get("questions") or []:
            if str(question).strip():
                section.questions.append(str(question).strip())
        for item in raw.get("findings") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            severity = str(item.get("severity", "note")).lower()
            if severity not in SEVERITIES:
                severity = "note"
            path = _clean_path(str(item.get("file", "")))
            try:
                line = int(item.get("line"))
            except (TypeError, ValueError):
                line = -1
            if line in valid_lines.get(path, set()):
                section.findings.append(Finding(severity, path, line, text))
            else:
                result.demoted += 1
                location = f"{path}:{item.get('line')}" if path else "no location"
                section.questions.append(f"(unverified location: {location}) {text}")
        result.sections[key] = section
    return result


def _escape_inline(text: str) -> str:
    """Neutralize @-mentions and HTML so model text cannot ping users or inject markup.

    Inline code spans are left alone: GitHub does not resolve mentions or render
    HTML inside them, and escaping would corrupt text such as ``vector<int>``.
    """
    parts = re.split(r"(`[^`\n]*`)", text)
    for index in range(0, len(parts), 2):
        part = parts[index].replace("@", "@\u200b")
        parts[index] = part.replace("<", "&lt;").replace(">", "&gt;")
    return "".join(parts)


def render_comment(
    result: ReviewResult,
    facts_md: str,
    head_sha: str,
    repo: str = "",
) -> str:
    lines: list[str] = [
        MARKER,
        "## Automated first-round review (AI-generated)",
        "",
        f"> Advisory only. This is not an approval or a change request, and it does not replace human review. "
        f"Verify each finding before acting on it. Reviewed commit `{head_sha[:10]}`. "
        f"Comment `/review` to refresh after new commits.",
        "",
        facts_md.strip(),
        "",
    ]
    link_base = (
        f"https://github.com/{repo}/blob/{head_sha}/" if repo and head_sha else ""
    )
    for key, title in SECTIONS:
        section = result.sections.get(key, SectionResult(missing=True))
        lines.append(f"### {title}")
        lines.append("")
        if section.missing:
            lines.append(
                "_The reviewer did not return this section; treat it as not checked._"
            )
            lines.append("")
            continue
        if section.summary:
            lines.append(_escape_inline(section.summary))
            lines.append("")
        for finding in section.findings:
            location = f"`{finding.file}:{finding.line}`"
            if link_base:
                location = f"[{location}]({link_base}{finding.file}#L{finding.line})"
            lines.append(
                f"- **{finding.severity}** {location}: {_escape_inline(finding.text)}"
            )
        if section.findings:
            lines.append("")
        if section.questions:
            lines.append("Questions for the author:")
            for question in section.questions:
                lines.append(f"- {_escape_inline(question)}")
            lines.append("")
        if not section.findings and not section.questions and not section.summary:
            lines.append("_No findings._")
            lines.append("")
    footer = [f"<sub>Model: `{result.model or 'unknown'}`."]
    if result.diff_truncated:
        footer.append(
            " The diff was truncated; files past the limit were not reviewed."
        )
    if result.demoted:
        footer.append(
            f" {result.demoted} finding(s) had no verifiable location and are listed as questions."
        )
    footer.append("</sub>")
    lines.append("".join(footer))
    comment = "\n".join(lines).rstrip() + "\n"
    if len(comment) > MAX_COMMENT_CHARS:
        comment = (
            comment[: MAX_COMMENT_CHARS - 120].rstrip() + "\n\n_(comment truncated)_\n"
        )
    return comment


CompleteFn = Callable[[list[dict[str, str]]], str]


def make_http_completer(
    api_url: str, api_key: str, model: str, timeout: int = 300, retries: int = 2
) -> CompleteFn:
    endpoint = api_url.rstrip("/") + "/chat/completions"

    def complete(messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            request = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return payload["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_error = exc
            time.sleep(2 * (attempt + 1))
        # Report only the exception class and HTTP status, never headers or body text.
        detail = (
            f"HTTP {last_error.code}"
            if isinstance(last_error, urllib.error.HTTPError)
            else type(last_error).__name__
        )
        raise RuntimeError(f"model request failed: {detail}")

    return complete


def review(
    system_prompt: str,
    checklist: str,
    facts_md: str,
    pr_meta: dict[str, Any],
    diff: str,
    complete: CompleteFn,
    model: str = "",
    max_diff_chars: int = DEFAULT_MAX_DIFF_CHARS,
) -> ReviewResult:
    diff, truncated = truncate_diff(diff, max_diff_chars)
    valid_lines = parse_diff_lines(diff)
    messages = build_messages(system_prompt, checklist, facts_md, pr_meta, diff)
    result = interpret_reply(extract_json_object(complete(messages)), valid_lines)
    result.diff_truncated = truncated
    result.model = model
    return result


def result_to_json(result: ReviewResult) -> dict[str, Any]:
    return {
        "model": result.model,
        "demoted": result.demoted,
        "diff_truncated": result.diff_truncated,
        "sections": {
            key: {
                "missing": section.missing,
                "summary": section.summary,
                "findings": [vars(f) for f in section.findings],
                "questions": section.questions,
            }
            for key, section in result.sections.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    here = Path(__file__).resolve().parent
    parser.add_argument("--diff-file", required=True)
    parser.add_argument("--facts-md", required=True)
    parser.add_argument("--pr-meta-json", required=True)
    parser.add_argument(
        "--checklist",
        default=str(here.parent.parent / "docs" / "pr_review_checklist.md"),
    )
    parser.add_argument("--prompt", default=str(here / "prompt.md"))
    parser.add_argument("--head-sha", default="")
    parser.add_argument(
        "--repo",
        default="",
        help="owner/name, used to link findings to the reviewed commit",
    )
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-json")
    parser.add_argument("--max-diff-chars", type=int, default=DEFAULT_MAX_DIFF_CHARS)
    parser.add_argument(
        "--model-response-file",
        help="read the model reply from a file instead of calling the API (tests and replay)",
    )
    args = parser.parse_args(argv)

    model = os.environ.get("PR_REVIEW_MODEL", "")
    if args.model_response_file:
        reply_text = Path(args.model_response_file).read_text(encoding="utf-8")

        def complete(_messages: list[dict[str, str]]) -> str:
            return reply_text
    else:
        api_url = os.environ.get("PR_REVIEW_API_URL", "")
        api_key = os.environ.get("PR_REVIEW_API_KEY", "")
        if not (api_url and api_key and model):
            print(
                "PR_REVIEW_API_URL, PR_REVIEW_API_KEY and PR_REVIEW_MODEL must all be set",
                file=sys.stderr,
            )
            return 2
        complete = make_http_completer(api_url, api_key, model)

    facts_md = Path(args.facts_md).read_text(encoding="utf-8")
    try:
        result = review(
            Path(args.prompt).read_text(encoding="utf-8"),
            Path(args.checklist).read_text(encoding="utf-8"),
            facts_md,
            json.loads(Path(args.pr_meta_json).read_text(encoding="utf-8")),
            Path(args.diff_file).read_text(encoding="utf-8", errors="replace"),
            complete,
            model=model,
            max_diff_chars=args.max_diff_chars,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"review failed: {exc}", file=sys.stderr)
        return 1

    Path(args.out_md).write_text(
        render_comment(result, facts_md, args.head_sha, args.repo), encoding="utf-8"
    )
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(result_to_json(result), indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
