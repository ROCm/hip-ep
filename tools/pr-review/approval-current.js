/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Keeps an approval through a merge of the base branch and dismisses it for
// anything else. GitHub's own "dismiss stale approvals" setting must be off;
// CODEOWNERS and the approval count stay with GitHub's ruleset.
//
// Commits that the approved commit lacks, other than those already on the base
// branch, must all be merges of the base branch. A merge keeps the approval
// when it equals git's automatic merge of its parents, or when its conflict
// resolution changes only documentation and comment lines.

const { execFileSync } = require('node:child_process');
const { mkdtempSync, rmSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');

const CONTEXT = 'approval-current';

const docPath = /^(docs|site)\/|\.md$/i;
const hashComments = /(\.(ya?ml|py|sh|bash|cmake|toml|ps1|psm1|bzl|bazel|txt)|(^|\/)(Dockerfile|CODEOWNERS|\.gitignore|\.gitattributes))$/i;
const slashComments = /\.(c|cc|cpp|cxx|h|hh|hpp|hxx|inc|hip|cu|cuh|js|cjs|mjs|ts|td|mlir|java|rs|go|proto)$/i;
// A comment that starts with "WORD:" may be a lit RUN/CHECK line, a lint
// pragma or a type annotation, and a shebang selects the interpreter. Both
// count as code.
const directive = /^(\/\/|#)\s*(?:[\w-]+:|expected-(?:error|warning|note|remark)(?:-re)?(?:\s|@|$)|expected-no-diagnostics\b|-{5,}\s*$)|^#!/;

function git(repo, args, input) {
  return execFileSync('git', ['-C', repo, ...args], {
    encoding: 'utf8', input, maxBuffer: 1 << 28, stdio: ['pipe', 'pipe', 'pipe'],
  });
}

// Exit status 1 means "no"; anything else is an error worth surfacing.
function gitTest(repo, args) {
  try {
    git(repo, args);
    return true;
  } catch (error) {
    if (error.status === 1) return false;
    throw error;
  }
}

// Line-based: only whole-line comments are dropped, so a comment after code
// on the same line counts as code. A "#" or "//" line inside a multi-line
// string is taken for a comment.
function codeLines(path, text) {
  const hash = hashComments.test(path);
  const slash = slashComments.test(path);
  const lines = [];
  let inBlock = false;
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (!line) {
      lines.push(raw);
      continue;
    }
    if (slash && inBlock) {
      const end = line.indexOf('*/');
      if (end !== -1) {
        inBlock = false;
        if (end !== line.length - 2) lines.push(raw);
      }
      continue;
    }
    if (directive.test(line)) lines.push(raw);
    else if (hash && line.startsWith('#')) continue;
    else if (slash && line.startsWith('//')) continue;
    else if (slash && line.startsWith('/*')) {
      const end = line.indexOf('*/', 2);
      if (end === -1) inBlock = true;
      else if (end !== line.length - 2) lines.push(raw);
    } else lines.push(raw);
  }
  return lines.join('\n');
}

// Blob text at <rev>:<path>, '' when absent, null when binary or non-regular.
function readFile(repo, rev, path) {
  const entry = git(repo, ['ls-tree', '-z', rev, '--', path]);
  if (!entry) return '';
  const [mode, type, sha] = entry.split('\t')[0].split(' ');
  if (type !== 'blob' || (mode !== '100644' && mode !== '100755')) return null;
  const text = git(repo, ['cat-file', 'blob', sha]);
  return text.includes('\0') ? null : text;
}

// Three-way merge of the code lines alone; null when they conflict.
function mergeCode(repo, ours, base, theirs) {
  const dir = mkdtempSync(join(tmpdir(), 'approval-current-'));
  try {
    const files = [['ours', ours], ['base', base], ['theirs', theirs]].map(([name, text]) => {
      const file = join(dir, name);
      writeFileSync(file, text);
      return file;
    });
    return git(repo, ['merge-file', '-p', ...files]);
  } catch (error) {
    if (error.status > 0) return null;
    throw error;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// Files in which <merge> differs from git's automatic merge of its parents,
// and the first of them whose difference is not documentation or comments.
function mergeResolution(repo, merge, ours, theirs) {
  const bases = git(repo, ['merge-base', '--all', ours, theirs]).split('\n').filter(Boolean);
  if (bases.length !== 1) return { files: [], code: 'a merge with no single merge base' };
  const [base] = bases;
  let auto;
  try {
    auto = git(repo, ['merge-tree', '--write-tree', '--no-messages', ours, theirs]);
  } catch (error) {
    if (error.status !== 1) throw error;
    auto = error.stdout;
  }
  auto = auto.split('\n')[0];
  const raw = git(repo, ['diff', '--raw', '--no-renames', '-z', auto, merge])
    .split('\0').filter(Boolean);
  const entries = [];
  for (let i = 0; i < raw.length; i += 2) {
    const [srcMode, dstMode] = raw[i].slice(1).split(' ');
    entries.push({ file: raw[i + 1], srcMode, dstMode });
  }
  const files = entries.map(e => e.file);
  const regularOrAbsent = m => m === '000000' || m === '100644' || m === '100755';
  for (const { file, srcMode, dstMode } of entries) {
    if (!regularOrAbsent(srcMode) || !regularOrAbsent(dstMode)) return { files, code: file };
    if (docPath.test(file) && srcMode !== '100755' && dstMode !== '100755') continue;
    if (srcMode !== dstMode) return { files, code: file };
    if (!hashComments.test(file) && !slashComments.test(file)) return { files, code: file };
    const text = [base, ours, theirs, merge].map(rev => readFile(repo, rev, file));
    if (text.includes(null)) return { files, code: file };
    // Line splicing can make a whole-line comment consume executable code.
    if (slashComments.test(file) && text.some(content => /\\[ \t]*\r?$/m.test(content)))
      return { files, code: file };
    const [b, o, t, m] = text.map(content => codeLines(file, content));
    if (mergeCode(repo, o, b, t) !== m) return { files, code: file };
  }
  return { files, code: null };
}

// Whether an approval of <approved> still covers <head>, with a reason.
function classify(repo, approved, head, baseRef) {
  if (approved === head) return { keep: true, reason: 'approved the current head' };
  if (!approved) return { keep: false, reason: 'the approval names no commit' };
  if (!gitTest(repo, ['rev-parse', '--verify', '--quiet', `${approved}^{commit}`]) ||
      !gitTest(repo, ['merge-base', '--is-ancestor', approved, head]))
    return { keep: false, reason: `the approved commit ${approved.slice(0, 9)} is no longer in the branch history` };
  const commits = git(repo, ['rev-list', '--parents', head, `^${approved}`, `^${baseRef}`])
    .split('\n').filter(Boolean).map(line => line.split(' '));
  const resolved = new Set();
  for (const [sha, ...parents] of commits) {
    const short = sha.slice(0, 9);
    const onBase = parents.filter(p => gitTest(repo, ['merge-base', '--is-ancestor', p, baseRef]));
    if (parents.length !== 2 || onBase.length !== 1)
      return { keep: false, reason: `commit ${short} is not a merge of the base branch` };
    const [ours, theirs] = parents;
    const { files, code } = mergeResolution(repo, sha, ours, theirs);
    if (code)
      return { keep: false, reason: `merge ${short} changes code in ${code} beyond the automatic merge` };
    files.forEach(file => resolved.add(file));
  }
  const detail = resolved.size ? `; resolved docs/comments in ${[...resolved].join(', ')}` : '';
  return { keep: true, reason: `only merges of the base branch since the approval${detail}` };
}

// The latest vote of each reviewer other than the author, when it approves.
function latestApprovals(pr, reviews) {
  const latest = new Map();
  for (const review of reviews) {
    if (review.user?.type !== 'User' || review.user.id === pr.user.id) continue;
    if (['APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'].includes(review.state))
      latest.set(review.user.login.toLowerCase(), review);
  }
  return [...latest.values()].filter(review => review.state === 'APPROVED');
}

function targetsBase(pr, base) {
  return pr.base.ref === base || pr.stack?.base?.ref === base;
}

async function evaluate(github, core, repo, number, base, head, options) {
  const params = { ...repo, pull_number: number };
  const { data: pr } = await github.rest.pulls.get(params);
  if (pr.state !== 'open' || !targetsBase(pr, base) || pr.head.sha !== head)
    throw new Error('Pull request closed, retargeted or updated during review');
  const reviews = await github.paginate(github.rest.pulls.listReviews, { ...params, per_page: 100 });
  const older = latestApprovals(pr, reviews).filter(review => review.commit_id !== head);
  if (!older.length) return { kept: 0, dismissed: 0 };

  const dir = options.repoDir();
  git(dir, ['fetch', '--quiet', '--no-tags', '--filter=blob:none', options.remote,
    `+refs/heads/${base}:refs/approval-current/base`,
    `+refs/pull/${number}/head:refs/approval-current/pr-${number}`]);
  if (git(dir, ['rev-parse', `refs/approval-current/pr-${number}`]).trim() !== head)
    throw new Error('Fetched pull request head does not match the event');

  const result = { kept: 0, dismissed: 0, failed: null };
  for (const review of older) {
    const login = review.user.login;
    const { keep, reason } = classify(dir, review.commit_id, head, 'refs/approval-current/base');
    if (keep) {
      result.kept++;
      core.notice(`PR ${number}: approval from ${login} kept: ${reason}`);
      continue;
    }
    core.notice(`PR ${number}: approval from ${login} dismissed: ${reason}`);
    try {
      await github.rest.pulls.dismissReview({
        ...params, review_id: review.id,
        message: `approval-current: ${reason}. Please review the new changes and approve again.`,
      });
      result.dismissed++;
    } catch (error) {
      core.warning(`Could not dismiss the approval from ${login}: ${error.message}`);
      result.failed ??= `Approval from ${login} is stale (${reason}); ask for a new review`;
    }
  }
  return result;
}

async function report(github, context, core, options = {}) {
  const { workflow_run: run, repository } = context.payload;
  const repo = context.repo;
  const base = repository.default_branch;
  const sha = run.head_sha;
  let tempDir;
  const opts = {
    remote: options.remote ?? `${context.serverUrl}/${repo.owner}/${repo.repo}.git`,
    repoDir: () => {
      if (!tempDir) {
        tempDir = mkdtempSync(join(options.tmp ?? tmpdir(), 'approval-current-git-'));
        git(tempDir, ['init', '--quiet', '--bare']);
      }
      return tempDir;
    },
  };
  const status = (state, description) => github.rest.repos.createCommitStatus({
    ...repo, sha, state, description: description.slice(0, 140), context: CONTEXT,
    target_url: `${context.serverUrl}/${repo.owner}/${repo.repo}/actions/runs/${context.runId}`,
  });
  try {
    // A queue entry was approved when it was queued, and a push to the PR
    // removes it from the queue.
    if (run.event === 'merge_group') {
      await status('success', 'Merge queue entries keep the approvals they were queued with');
      return;
    }
    // A commit status is shared by every open PR with this SHA targeting main.
    const associated = await github.paginate(github.rest.repos.listPullRequestsAssociatedWithCommit, {
      ...repo, commit_sha: sha, per_page: 100,
    });
    const numbers = associated
      .filter(pr => pr.state === 'open' && pr.head.sha === sha && targetsBase(pr, base))
      .map(pr => pr.number);
    if (!numbers.length) return;
    await status('pending', 'Checking whether earlier approvals still cover this head');
    let kept = 0;
    let dismissed = 0;
    for (const number of numbers) {
      const result = await evaluate(github, core, repo, number, base, sha, opts);
      if (result.failed) {
        await status('failure', result.failed);
        return;
      }
      kept += result.kept;
      dismissed += result.dismissed;
    }
    const parts = [];
    if (kept) parts.push(`${kept} approval(s) kept across merges of ${base}`);
    if (dismissed) parts.push(`${dismissed} stale approval(s) dismissed`);
    await status('success', parts.length ? parts.join('; ') : 'No earlier approvals to carry over');
  } catch (error) {
    await status('error', 'Could not check earlier approvals; see workflow log');
    throw error;
  } finally {
    if (tempDir) rmSync(tempDir, { recursive: true, force: true });
  }
}

module.exports = { report, classify, codeLines };
