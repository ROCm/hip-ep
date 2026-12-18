#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Show the recent merge-queue history of a GitHub repo (default ROCm/hip-ep).

For each of the last N times a PR was added to the merge queue, report whether it
was merged, removed (with GitHub's removal reason and who removed it), or is still
in the queue, plus the enqueue time, the removal/merge time, and the time spent in
the queue. Times are shown in Beijing time by default.

Data sources (via the `gh` CLI, which must be logged in):
  * REST  /repos/{repo}/issues/events  - repo-wide events, newest first; used to find
    the most recent N `added_to_merge_queue` events (GitHub keeps ~90 days).
  * GraphQL timelineItems per PR       - add/remove events with the removal `reason`.
  * GraphQL repository.mergeQueue      - live state/position of PRs still queued.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None


def gh(args, input_=None):
    r = subprocess.run(["gh"] + args, input=input_, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"gh {' '.join(args[:2])} failed: {r.stderr.strip()}")
    return r.stdout


def graphql(query):
    out = json.loads(
        gh(["api", "graphql", "--input", "-"], json.dumps({"query": query}))
    )
    if out.get("errors"):
        sys.exit(f"GraphQL error: {out['errors']}")
    return out["data"]


def parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def recent_adds(repo, n, max_pages):
    """Newest-first `added_to_merge_queue` events, up to n of them."""
    adds = []
    for page in range(1, max_pages + 1):
        events = json.loads(
            gh(["api", f"repos/{repo}/issues/events?per_page=100&page={page}"])
        )
        if not events:
            break
        for e in events:
            if e.get("event") == "added_to_merge_queue":
                adds.append(e)
                if len(adds) >= n:
                    return adds, page
    return adds, page


TIMELINE_FIELDS = """
  number title url state author { login }
  timelineItems(last: 100, itemTypes: [ADDED_TO_MERGE_QUEUE_EVENT, REMOVED_FROM_MERGE_QUEUE_EVENT, MERGED_EVENT]) {
    nodes { __typename
      ... on AddedToMergeQueueEvent { createdAt actor { login } enqueuer { login } }
      ... on RemovedFromMergeQueueEvent { createdAt actor { login } reason }
      ... on MergedEvent { createdAt }
    }
  }
"""


def pr_timelines(repo, numbers):
    owner, name = repo.split("/", 1)
    result = {}
    numbers = sorted(set(numbers))
    for i in range(0, len(numbers), 25):
        chunk = numbers[i : i + 25]
        parts = [
            f"p{n}: pullRequest(number: {n}) {{ {TIMELINE_FIELDS} }}" for n in chunk
        ]
        q = f'{{ repository(owner: "{owner}", name: "{name}") {{ {" ".join(parts)} }} }}'
        repo_data = graphql(q)["repository"]
        for n in chunk:
            if repo_data.get(f"p{n}"):
                result[n] = repo_data[f"p{n}"]
    return result


def live_queue(repo, branch):
    owner, name = repo.split("/", 1)
    arg = f'(branch: "{branch}")' if branch else ""
    q = f'''{{ repository(owner: "{owner}", name: "{name}") {{
      mergeQueue{arg} {{ url entries(first: 100) {{ nodes {{
        state position enqueuedAt pullRequest {{ number }} }} }} }} }} }}'''
    mq = graphql(q)["repository"]["mergeQueue"]
    if not mq:
        return None, {}
    return mq["url"], {e["pullRequest"]["number"]: e for e in mq["entries"]["nodes"]}


def build_attempts(timelines, queued):
    """Pair each AddedToMergeQueue event with the next removal/merge of the same PR."""
    attempts = []
    for num, pr in timelines.items():
        nodes = sorted(pr["timelineItems"]["nodes"], key=lambda x: x["createdAt"])
        for idx, ev in enumerate(nodes):
            if ev["__typename"] != "AddedToMergeQueueEvent":
                continue
            a = {
                "pr": num,
                "title": pr["title"],
                "url": pr["url"],
                "author": (pr.get("author") or {}).get("login", ""),
                "enqueuer": ((ev.get("enqueuer") or ev.get("actor")) or {}).get(
                    "login", ""
                ),
                "added": ev["createdAt"],
                "ended": None,
                "status": None,
                "reason": "",
                "removed_by": "",
            }
            merged = False
            for nxt in nodes[idx + 1 :]:
                t = nxt["__typename"]
                if t == "AddedToMergeQueueEvent":
                    break
                if t == "MergedEvent":
                    merged = True
                    a["ended"] = a["ended"] or nxt["createdAt"]
                elif t == "RemovedFromMergeQueueEvent":
                    a["ended"] = nxt["createdAt"]
                    a["reason"] = (nxt.get("reason") or "").strip()
                    a["removed_by"] = (nxt.get("actor") or {}).get("login", "")
                    if a["reason"].lower() == "merged":
                        merged = True
                    break
            if merged:
                a["status"] = "MERGED"
            elif a["ended"]:
                a["status"] = "REMOVED"
            elif num in queued:
                q = queued[num]
                a["status"] = "IN QUEUE"
                a["reason"] = f"{q['state']} #{q['position']}"
                a["position"] = q["position"]
            else:
                a["status"] = "UNKNOWN"
            attempts.append(a)
    return attempts


FAILED_CONCLUSIONS = {"failure", "timed_out", "action_required", "startup_failure"}


def is_check_failure(a):
    r = a["reason"].lower()
    return a["status"] == "REMOVED" and ("fail" in r or "timed" in r or "timeout" in r)


def failed_checks(repo, attempt, analyze=True):
    """Failed checks of the merge group(s) built for this queue attempt.

    GitHub runs merge-group CI on `gh-readonly-queue/<base>/pr-<N>-<sha>`. Take the
    merge_group workflow runs for this PR created while it was in the queue, then list
    the failed check runs on those commits (covers Actions jobs and external checks).
    The workflow run itself often ends as "cancelled" once the group is destroyed, so
    individual failed jobs are what matter.
    """
    rng = f"{attempt['added']}..{attempt['ended']}"
    runs, page = [], 1
    while True:
        data = json.loads(
            gh(
                [
                    "api",
                    f"repos/{repo}/actions/runs?event=merge_group&per_page=100&page={page}&created={rng}",
                ]
            )
        )
        batch = data.get("workflow_runs", [])
        runs += [
            r for r in batch if f"/pr-{attempt['pr']}-" in (r.get("head_branch") or "")
        ]
        if len(batch) < 100:
            break
        page += 1
    run_names = {r["id"]: r["name"] for r in runs}
    out, seen = [], set()
    for sha in dict.fromkeys(r["head_sha"] for r in runs):
        checks = json.loads(
            gh(
                [
                    "api",
                    f"repos/{repo}/commits/{sha}/check-runs?filter=latest&per_page=100",
                ]
            )
        )
        for c in checks.get("check_runs", []):
            if c.get("conclusion") not in FAILED_CONCLUSIONS:
                continue
            url = c.get("html_url") or c.get("details_url") or ""
            m = re.search(r"/actions/runs/(\d+)", url)
            run_id = int(m.group(1)) if m else None
            if url in seen:
                continue
            seen.add(url)
            ann = []
            if (c.get("output") or {}).get("annotations_count"):
                ann = json.loads(
                    gh(["api", f"repos/{repo}/check-runs/{c['id']}/annotations"])
                )
            out.append(
                {
                    "annotations": ann,
                    "workflow": run_names.get(
                        run_id, (c.get("app") or {}).get("name", "")
                    ),
                    "job": c["name"],
                    "conclusion": c["conclusion"],
                    "completed": c.get("completed_at"),
                    "url": url,
                    "run_url": f"https://github.com/{repo}/actions/runs/{run_id}"
                    if run_id
                    else "",
                }
            )
    out.sort(key=lambda x: x.get("completed") or "")
    if analyze:
        for c in out:
            c["cause"], c["evidence"] = analyze_failure(repo, c)
    for c in out:
        c.pop("annotations", None)
    if not out:  # no failed check found: still point at the merge-group runs
        out = [
            {
                "workflow": r["name"],
                "job": f"(run {r['conclusion'] or r['status']})",
                "conclusion": r["conclusion"],
                "completed": r["updated_at"],
                "url": r["html_url"],
                "run_url": r["html_url"],
                "cause": "",
                "evidence": [],
            }
            for r in runs
        ]
    return out


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ?")
EXC_RE = re.compile(r"^(\w+\.)*\w*(Error|Exception|Failure)\b.*?: \S")
ERR_RE = re.compile(
    r"(\[ERROR\]|^ERROR[: ]|^Error: |^FAILED |^E\s{2,}|fatal error|error C\d+|error: |Traceback|Segmentation fault|timed out|out of memory|Killed|No space left)",
    re.I,
)
NOISE_RE = re.compile(
    r"Process completed with exit code|Node\.js \d+ is deprecated|DeprecationWarning|^##\[(group|endgroup)\]",
    re.I,
)


def job_log(repo, job_id):
    """Job log as plain text lines (ANSI/control chars and timestamps removed)."""
    r = subprocess.run(
        [
            "gh",
            "api",
            "--allow-escape-sequences",
            f"repos/{repo}/actions/jobs/{job_id}/logs",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if r.returncode != 0:
        return []
    text = ANSI_RE.sub("", r.stdout)
    text = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)
    return [TS_RE.sub("", ln).rstrip() for ln in text.splitlines()]


def analyze_failure(repo, check):
    """Return (cause, evidence_lines) for one failed check run."""
    evidence, cause = [], ""
    ann = [
        x.get("message", "").strip()
        for x in check.get("annotations", [])
        if x.get("annotation_level") == "failure"
        and not NOISE_RE.search(x.get("message", ""))
    ]
    m = re.search(r"/job/(\d+)", check.get("url", ""))
    lines = job_log(repo, m.group(1)) if m else []

    # Drop echoed step scripts (between "##[group]Run ..." and "##[endgroup]").
    out, in_run = [], False
    for ln in lines:
        if ln.startswith("##[group]Run "):
            in_run = True
            continue
        if ln.startswith("##[endgroup]"):
            in_run = False
            continue
        if not in_run:
            out.append(ln)

    # Markdown result tables: keep header + rows flagged REGRESSION / FAIL.
    header, rows, limit = None, [], ""
    for ln in out:
        if ln.startswith("|") and not set(ln) <= set("|-: "):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if any(c.upper() in ("REGRESSION", "FAIL", "FAILED") for c in cells):
                rows.append(ln)
            elif header is None or not rows:
                header = ln
        if re.search(r"fail above|threshold|tolerance", ln, re.I) and not limit:
            limit = ln.strip()
    regress = [r for r in rows if "REGRESSION" in r.upper()]

    errs = []
    for ln in out:
        t = ln.strip().replace("##[error]", "")
        if not t or NOISE_RE.search(ln):
            continue
        if EXC_RE.match(t) or ERR_RE.search(t):
            if t not in errs:
                errs.append(t)
    excs = [e for e in errs if EXC_RE.match(e)]

    if regress:
        parts = []
        for r in regress:
            cells = [c.strip() for c in r.strip("|").split("|")]
            delta = next(
                (c for c in cells if re.fullmatch(r"[+-]?\d+(\.\d+)?%", c)), ""
            )
            parts.append(
                f"{cells[0]} {cells[1] if len(cells) > 2 else ''} {delta}".replace(
                    "  ", " "
                ).strip()
            )
        lim = re.search(r"above ([+-]?[\d.]+%)", limit)
        cause = (
            "regression vs main: "
            + ", ".join(parts)
            + (f" (limit {lim.group(1)})" if lim else "")
        )
        if limit:
            evidence_note = limit
        evidence = (
            ([header] if header else []) + regress + ([evidence_note] if limit else [])
        )
    elif excs:
        cause = excs[-1]
        evidence = (
            [e for e in errs if e != cause][-5:]
            + ([header] if rows and header else [])
            + rows[:5]
        )
    elif rows:
        cause = f"{len(rows)} model(s) FAIL"
        evidence = ([header] if header else []) + rows + errs[-4:]
    elif ann:
        cause = ann[0]
        evidence = errs[-4:]
    elif errs:
        cause = errs[-1]
        evidence = errs[-6:-1]
    else:
        cause = "(no error line found in the log; open the link)"
    if not regress and ann and re.search(r"result is '(failure|cancelled)'", ann[0]):
        cause = (
            "gate: " + ann[0]
        )  # gate/summary jobs only re-raise another job's failure
        evidence = []
    return cause, [e[:200] for e in evidence[:8]]


def fmt_dur(start, end):
    if not start or not end:
        return ""
    secs = int((parse_ts(end) - parse_ts(start)).total_seconds())
    h, rem = divmod(secs, 3600)
    return f"{h}h{rem // 60:02d}m" if h else f"{rem // 60}m{rem % 60:02d}s"


def print_table(headers, rows, right=()):
    """Print rows as a box-drawn table; column indexes in `right` are right-aligned."""
    widths = (
        [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
        if rows
        else [len(h) for h in headers]
    )

    def line(left, mid, right):
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def fmt(cells):
        return (
            "│"
            + "│".join(
                f" {str(c):>{w}} " if i in right else f" {str(c):<{w}} "
                for i, (c, w) in enumerate(zip(cells, widths))
            )
            + "│"
        )

    print(line("┌", "┬", "┐"))
    print(fmt(headers))
    print(line("├", "┼", "┤"))
    for r in rows:
        print(fmt(r))
    print(line("└", "┴", "┘"))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--repo", default="ROCm/hip-ep", help="owner/name (default ROCm/hip-ep)"
    )
    ap.add_argument(
        "-n",
        "--last",
        type=int,
        default=20,
        help="number of recent enqueues to show (default 20)",
    )
    ap.add_argument(
        "--branch",
        default=None,
        help="merge-queue branch for the live queue (default: repo default branch)",
    )
    ap.add_argument(
        "--status",
        default=None,
        help="comma list filter: merged,removed,queued,unknown",
    )
    ap.add_argument(
        "--user",
        default=None,
        help="only PRs whose author or enqueuer matches this login (case-insensitive substring)",
    )
    ap.add_argument(
        "--tz",
        default="Asia/Shanghai",
        help="display timezone (default Asia/Shanghai = Beijing); 'utc' for UTC",
    )
    ap.add_argument(
        "--max-pages",
        type=int,
        default=30,
        help="max pages of 100 repo events to scan (default 30)",
    )
    ap.add_argument(
        "--no-checks",
        action="store_true",
        help="skip looking up failed CI jobs for failed_checks removals",
    )
    ap.add_argument(
        "--no-analyze",
        action="store_true",
        help="do not download failed job logs to analyze the cause",
    )
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    if args.tz.lower() == "utc":
        tz, tzname = timezone.utc, "UTC"
    elif ZoneInfo:
        tz, tzname = ZoneInfo(args.tz), args.tz
    else:
        tz, tzname = timezone(timedelta(hours=8)), "UTC+8"

    def local(s):
        return parse_ts(s).astimezone(tz).strftime("%m-%d %H:%M") if s else ""

    adds, pages = recent_adds(args.repo, args.last, args.max_pages)
    if not adds:
        sys.exit(
            f"No added_to_merge_queue events found in the last {pages} pages of {args.repo} events."
        )
    cutoff = adds[-1]["created_at"]

    timelines = pr_timelines(args.repo, [e["issue"]["number"] for e in adds])
    queue_url, queued = live_queue(args.repo, args.branch)
    attempts = [a for a in build_attempts(timelines, queued) if a["added"] >= cutoff]
    attempts.sort(key=lambda a: a["added"], reverse=True)
    attempts = attempts[: args.last]
    # Live queue first in queue order (#1 on top), then history newest first.
    attempts.sort(
        key=lambda a: (0, a["position"]) if a["status"] == "IN QUEUE" else (1, 0)
    )

    if args.status:
        want = {
            s.strip().upper().replace("QUEUED", "IN QUEUE")
            for s in args.status.split(",")
        }
        attempts = [a for a in attempts if a["status"] in want]
    if args.user:
        u = args.user.lower()
        attempts = [
            a
            for a in attempts
            if u in a["author"].lower() or u in a["enqueuer"].lower()
        ]

    for a in attempts:
        a["duration"] = fmt_dur(a["added"], a["ended"])
        a["added_local"] = local(a["added"])
        a["ended_local"] = local(a["ended"])
        if is_check_failure(a) and not args.no_checks:
            a["failed_checks"] = failed_checks(
                args.repo, a, analyze=not args.no_analyze
            )

    if args.json:
        print(
            json.dumps(
                {
                    "repo": args.repo,
                    "timezone": tzname,
                    "queue_url": queue_url,
                    "attempts": attempts,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    counts = Counter(a["status"] for a in attempts)
    now = datetime.now(tz).strftime("%Y-%m-%d %H:%M")
    print(f"Merge queue history: {args.repo}   (times in {tzname}, generated {now})")
    if queue_url:
        print(f"Live queue: {queue_url}  ({len(queued)} PR(s) queued now)")
    print(
        f"Last {len(attempts)} enqueue(s) since {local(cutoff)}: "
        + ", ".join(
            f"{k} {counts[k]}"
            for k in ("MERGED", "REMOVED", "IN QUEUE", "UNKNOWN")
            if counts[k]
        )
    )
    print()
    rows = []
    for a in attempts:
        why = a["reason"]
        if a["status"] == "REMOVED" and a["removed_by"]:
            why = f"{why} ({a['removed_by']})" if why else f"by {a['removed_by']}"
        elif a["status"] == "MERGED":
            why = ""
        title = a["title"] if len(a["title"]) <= 60 else a["title"][:59] + "…"
        rows.append(
            [
                f"#{a['pr']}",
                a["status"],
                a["added_local"],
                a["ended_local"],
                a["duration"],
                a["enqueuer"],
                why,
                title,
            ]
        )
    print_table(
        [
            "PR",
            "Status",
            "Enqueued",
            "Removed/Merged",
            "In queue",
            "Enqueuer",
            "Reason (removed by)",
            "Title",
        ],
        rows,
        right={4},
    )
    print()

    removed = [a for a in attempts if a["status"] == "REMOVED"]
    if removed:
        print("Removal reasons:")
        print_table(
            ["Reason", "Count"],
            [
                [r, str(c)]
                for r, c in Counter(
                    a["reason"] or "(none)" for a in removed
                ).most_common()
            ],
            right={1},
        )
        print()

    failed = [a for a in attempts if a.get("failed_checks") is not None]
    if failed:
        print("Failed checks (CI of the merge group that got the PR removed):")
        rows = []
        for a in failed:
            if not a["failed_checks"]:
                rows.append(
                    [
                        f"#{a['pr']}",
                        a["ended_local"],
                        "(no merge_group run found)",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
            for c in a["failed_checks"]:
                job = c["job"] if len(c["job"]) <= 50 else c["job"][:49] + "…"
                cause = c.get("cause", "")
                cause = cause if len(cause) <= 60 else cause[:59] + "…"
                rows.append(
                    [
                        f"#{a['pr']}",
                        a["ended_local"],
                        c["workflow"],
                        job,
                        c["conclusion"] or "",
                        cause,
                        c["url"],
                    ]
                )
        print_table(
            ["PR", "Removed", "Workflow", "Failed job", "Result", "Cause", "Link"], rows
        )

        # Gate jobs only re-raise another job's failure; leave them out of the details.
        detailed = [
            (a, c)
            for a in failed
            for c in a["failed_checks"]
            if c.get("cause") and not c["cause"].startswith("gate:")
        ]
        if detailed:
            print()
            print("Failure analysis (from the failed job logs):")
            for a, c in detailed:
                print()
                print(f"  #{a['pr']}  {c['workflow']} / {c['job']}")
                print(f"    Cause: {c['cause']}")
                for e in c.get("evidence", []):
                    print(f"      {e}")
                print(f"    Link:  {c['url']}")


if __name__ == "__main__":
    main()
