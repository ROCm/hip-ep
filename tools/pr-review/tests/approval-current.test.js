/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { mkdirSync, mkdtempSync, rmSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { dirname, join } = require('node:path');
const test = require('node:test');
const { report, classify, codeLines } = require('../approval-current.js');

Object.assign(process.env, {
  GIT_AUTHOR_NAME: 'test', GIT_AUTHOR_EMAIL: 'test@example.com',
  GIT_COMMITTER_NAME: 'test', GIT_COMMITTER_EMAIL: 'test@example.com',
  GIT_CONFIG_NOSYSTEM: '1',
});

const roots = [];
test.after(() => roots.forEach(dir => rmSync(dir, { recursive: true, force: true })));

const ci = (comment, extra = '') =>
  `# CI workflow\n# ${comment}\nname: ci\non: push\njobs:\n  a:\n    runs-on: x\n${extra}    steps: []\n`;
const cpp = (comment, body = 'return 0;') =>
  `// ${comment}\nint main() {\n  ${body}\n}\n`;
const start = {
  'ci.yml': ci('first'),
  'README.md': 'Title\n\nIntro.\n',
  'src.cpp': cpp('entry point'),
  'notes.dat': 'one\ntwo\n',
  'test.mlir': '// RUN: opt %s\n// CHECK: foo\nfunc\n',
};

// A repository with main and a PR branch "topic" that changes notes.dat.
function setup() {
  const dir = mkdtempSync(join(tmpdir(), 'approval-current-test-'));
  roots.push(dir);
  const g = (...args) => execFileSync('git', ['-C', dir, ...args], { encoding: 'utf8', stdio: 'pipe' }).trim();
  g('init', '--quiet', '-b', 'main');
  g('config', 'core.autocrlf', 'false');
  const write = files => {
    for (const [name, text] of Object.entries(files)) {
      mkdirSync(dirname(join(dir, name)), { recursive: true });
      writeFileSync(join(dir, name), text);
    }
  };
  const commit = (files, message = 'change') => {
    write(files);
    g('add', '-A');
    g('commit', '--quiet', '-m', message);
    return g('rev-parse', 'HEAD');
  };
  const on = branch => g('checkout', '--quiet', branch);
  // Merge main into topic, resolving conflicts with <resolution>.
  // <extra> is added to the merge commit even when the merge is clean.
  const mergeMain = (resolution = {}, extra = {}) => {
    on('topic');
    let conflicted = false;
    try {
      g('merge', '--quiet', '--no-edit', '--no-ff', 'main');
    } catch {
      conflicted = true;
    }
    write({ ...resolution, ...extra });
    g('add', '-A');
    if (conflicted) g('commit', '--quiet', '--no-edit');
    else if (Object.keys(extra).length) g('commit', '--quiet', '--amend', '--no-edit');
    return g('rev-parse', 'HEAD');
  };
  commit(start, 'base');
  g('checkout', '--quiet', '-b', 'topic');
  const approved = commit({ 'notes.dat': 'one\ntwo\nthree\n' }, 'pr');
  return { dir, g, commit, on, mergeMain, approved };
}

// One scenario: change the PR, change main, merge main into the PR.
function scenario({ pr = {}, main = {}, resolution = {}, extra = {} }) {
  const r = setup();
  if (Object.keys(pr).length) r.approved = r.commit(pr, 'pr edit');
  r.on('main');
  if (Object.keys(main).length) r.commit(main, 'main edit');
  const head = r.mergeMain(resolution, extra);
  return { ...r, head, result: classify(r.dir, r.approved, head, 'main') };
}

test('a clean merge of main keeps the approval', () => {
  const { result } = scenario({ main: { 'README.md': 'Title\n\nIntro from main.\n' } });
  assert.equal(result.keep, true);
  assert.doesNotMatch(result.reason, /resolved/);
});

test('a resolved Markdown conflict keeps the approval', () => {
  const { result } = scenario({
    pr: { 'README.md': 'Title from PR\n\nIntro.\n' },
    main: { 'README.md': 'Title from main\n\nIntro.\n' },
    resolution: { 'README.md': 'Title from both\n\nIntro.\n' },
  });
  assert.equal(result.keep, true, result.reason);
  assert.match(result.reason, /README\.md/);
});

test('a resolved workflow comment conflict keeps the approval', () => {
  const { result } = scenario({
    pr: { 'ci.yml': ci('PR wording') },
    main: { 'ci.yml': ci('main wording') },
    resolution: { 'ci.yml': ci('merged wording') },
  });
  assert.equal(result.keep, true, result.reason);
  assert.match(result.reason, /ci\.yml/);
});

test('a resolved workflow code conflict dismisses the approval', () => {
  const { result } = scenario({
    pr: { 'ci.yml': ci('first', '    timeout-minutes: 5\n') },
    main: { 'ci.yml': ci('first', '    if: always()\n') },
    resolution: { 'ci.yml': ci('first', '    timeout-minutes: 5\n    if: always()\n') },
  });
  assert.equal(result.keep, false);
  assert.match(result.reason, /changes code in ci\.yml/);
});

test('a code edit slipped into a comment resolution dismisses the approval', () => {
  const { result } = scenario({
    pr: { 'ci.yml': ci('PR wording') },
    main: { 'ci.yml': ci('main wording') },
    resolution: { 'ci.yml': ci('merged wording').replace('on: push', 'on: pull_request') },
  });
  assert.equal(result.keep, false);
});

test('a code edit in an otherwise clean merge dismisses the approval', () => {
  const { result } = scenario({
    main: { 'README.md': 'Title\n\nIntro from main.\n' },
    extra: { 'src.cpp': cpp('entry point', 'return 1;') },
  });
  assert.equal(result.keep, false);
  assert.match(result.reason, /src\.cpp/);
});

test('C++ comment conflicts keep the approval, code conflicts do not', () => {
  const comment = scenario({
    pr: { 'src.cpp': cpp('PR comment') },
    main: { 'src.cpp': cpp('main comment') },
    resolution: { 'src.cpp': cpp('merged comment') },
  });
  assert.equal(comment.result.keep, true, comment.result.reason);
  const code = scenario({
    pr: { 'src.cpp': cpp('entry point', 'return 2;') },
    main: { 'src.cpp': cpp('entry point', 'return 3;') },
    resolution: { 'src.cpp': cpp('entry point', 'return 3;') },
  });
  assert.equal(code.result.keep, false);
});

test('a lit CHECK line counts as code', () => {
  const { result } = scenario({
    pr: { 'test.mlir': '// RUN: opt %s\n// CHECK: bar\nfunc\n' },
    main: { 'test.mlir': '// RUN: opt %s\n// CHECK: baz\nfunc\n' },
    resolution: { 'test.mlir': '// RUN: opt %s\n// CHECK: baz\nfunc\n' },
  });
  assert.equal(result.keep, false);
});

test('a conflict in a file type without known comments dismisses the approval', () => {
  const { result } = scenario({
    pr: { 'notes.dat': 'one\nPR\n' },
    main: { 'notes.dat': 'one\nmain\n' },
    resolution: { 'notes.dat': 'one\nboth\n' },
  });
  assert.equal(result.keep, false);
  assert.match(result.reason, /notes\.dat/);
});

test('two merges of main in a row keep the approval', () => {
  const r = setup();
  r.on('main');
  r.commit({ 'README.md': 'Title\n\nIntro one.\n' });
  r.mergeMain();
  r.on('main');
  r.commit({ 'docs/a.md': 'A\n' });
  const head = r.mergeMain();
  assert.equal(classify(r.dir, r.approved, head, 'main').keep, true);
});

test('a new commit after the approval dismisses it', () => {
  const r = setup();
  const head = r.commit({ 'README.md': 'Title\n\nA doc edit is still a new commit.\n' });
  const result = classify(r.dir, r.approved, head, 'main');
  assert.equal(result.keep, false);
  assert.match(result.reason, /not a merge of the base branch/);
});

test('a merge of a branch other than main dismisses the approval', () => {
  const r = setup();
  r.g('checkout', '--quiet', '-b', 'side', 'main');
  r.commit({ 'src.cpp': cpp('entry point', 'return 4;') });
  r.on('topic');
  r.g('merge', '--quiet', '--no-edit', 'side');
  const head = r.g('rev-parse', 'HEAD');
  assert.equal(classify(r.dir, r.approved, head, 'main').keep, false);
});

test('rewritten history dismisses the approval', () => {
  const r = setup();
  r.g('commit', '--quiet', '--amend', '-m', 'reworded');
  const head = r.g('rev-parse', 'HEAD');
  const result = classify(r.dir, r.approved, head, 'main');
  assert.equal(result.keep, false);
  assert.match(result.reason, /no longer in the branch history/);
});

test('a missing approved commit dismisses without throwing', () => {
  const r = setup();
  const head = r.g('rev-parse', 'HEAD');
  const result = classify(r.dir, 'deadbeef'.repeat(5), head, 'main');
  assert.equal(result.keep, false);
  assert.match(result.reason, /no longer in the branch history/);
});

test('an add/add comment-only conflict where base lacks the file keeps the approval', () => {
  const { result } = scenario({
    pr: { 'added.cpp': cpp('PR comment') },
    main: { 'added.cpp': cpp('main comment') },
    resolution: { 'added.cpp': cpp('merged comment') },
  });
  assert.equal(result.keep, true, result.reason);
});

test('changing a file executable bit in a merge dismisses the approval', () => {
  const r = setup();
  r.on('main');
  r.commit({ 'README.md': 'Title\n\nIntro from main.\n' });
  r.mergeMain();
  r.g('update-index', '--chmod=+x', 'ci.yml');
  r.g('commit', '--quiet', '--amend', '--no-edit');
  const head = r.g('rev-parse', 'HEAD');
  const result = classify(r.dir, r.approved, head, 'main');
  assert.equal(result.keep, false);
  assert.match(result.reason, /ci\.yml/);
});

test('a symlink added in a merge dismisses the approval even if its target looks like a comment', () => {
  const r = setup();
  r.on('main');
  r.commit({ 'README.md': 'Title\n\nIntro from main.\n' });
  r.mergeMain();
  const blob = execFileSync('git', ['-C', r.dir, 'hash-object', '-w', '--stdin'], {
    input: '// target', encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'],
  }).trim();
  r.g('update-index', '--add', '--cacheinfo', `120000,${blob},link.cpp`);
  r.g('commit', '--quiet', '--amend', '--no-edit');
  const head = r.g('rev-parse', 'HEAD');
  const result = classify(r.dir, r.approved, head, 'main');
  assert.equal(result.keep, false);
  assert.match(result.reason, /link\.cpp/);
});

test('codeLines drops whole-line comments only', () => {
  assert.equal(codeLines('a.yml', '# c\nkey: 1 # trailing\n\n  # indented\n'), 'key: 1 # trailing\n\n');
  assert.equal(codeLines('a.yml', '#!/bin/sh\n# NOTE: kept\n'), '#!/bin/sh\n# NOTE: kept\n');
  assert.equal(codeLines('a.cpp', '/* a\n * b\n */\nint x;\n/* c */ int y;\n// d\n'), 'int x;\n/* c */ int y;\n');
  assert.equal(codeLines('a.cpp', '/* note */ return 1; /* tail */\n'), '/* note */ return 1; /* tail */\n');
  assert.equal(codeLines('a.cpp', '/* open\n*/ return 1; /* tail */\n'), '*/ return 1; /* tail */\n');
  assert.equal(codeLines('a.cpp', '#include <x>\n'), '#include <x>\n');
});

// report() against a local remote and a mocked REST boundary.
async function run({ reviews, event = 'pull_request', dismissFails = false, mutate, base = 'main', stack = null } = {}) {
  const r = setup();
  r.on('main');
  r.commit({ 'README.md': 'Title\n\nIntro from main.\n' });
  let head = r.mergeMain();
  if (mutate) head = mutate(r);
  r.g('update-ref', 'refs/pull/7/head', head);
  const pr = { number: 7, state: 'open', base: { ref: base }, stack, head: { sha: head }, user: { id: 'author' } };
  const statuses = [];
  const dismissed = [];
  const github = {
    paginate: async (method, params) => method(params),
    rest: {
      repos: {
        listPullRequestsAssociatedWithCommit: () => [pr],
        createCommitStatus: status => statuses.push(status),
      },
      pulls: {
        get: () => ({ data: pr }),
        listReviews: () => reviews({ approved: r.approved, head }),
        dismissReview: params => {
          if (dismissFails) throw new Error('forbidden');
          dismissed.push(params.review_id);
        },
      },
    },
  };
  const sha = event === 'merge_group' ? 'queue-sha' : head;
  const context = {
    repo: { owner: 'ROCm', repo: 'hip-ep' }, serverUrl: 'https://github.com', runId: 1,
    payload: { repository: { default_branch: 'main' }, workflow_run: { head_sha: sha, event } },
  };
  const notes = [];
  const core = { notice: m => notes.push(m), warning: m => notes.push(m) };
  await report(github, context, core, { remote: r.dir });
  statuses.forEach(s => assert.equal(s.context, 'approval-current'));
  return { statuses, dismissed, notes, final: statuses.at(-1) };
}

const review = (id, login, state, commit_id) => ({ id, user: { login, id: login, type: 'User' }, state, commit_id });

test('report keeps an approval across a clean merge of main', async () => {
  const { final, dismissed } = await run({ reviews: ({ approved }) => [review(1, 'r', 'APPROVED', approved)] });
  assert.equal(final.state, 'success');
  assert.match(final.description, /1 approval\(s\) kept/);
  assert.deepEqual(dismissed, []);
});

test('report dismisses only the stale approval', async () => {
  const { final, dismissed } = await run({
    mutate: r => r.commit({ 'src.cpp': cpp('entry point', 'return 5;') }),
    reviews: ({ approved, head }) => [
      review(1, 'old', 'APPROVED', approved),
      review(2, 'new', 'APPROVED', head),
      review(3, 'author', 'APPROVED', approved),
      { ...review(4, 'bot', 'APPROVED', approved), user: { login: 'bot', id: 'bot', type: 'Bot' } },
      review(5, 'changed', 'APPROVED', approved),
      review(6, 'changed', 'CHANGES_REQUESTED', approved),
    ],
  });
  assert.equal(final.state, 'success');
  assert.deepEqual(dismissed, [1]);
  assert.match(final.description, /1 stale approval\(s\) dismissed/);
});

test('report fails when it cannot dismiss a stale approval', async () => {
  const { final } = await run({
    dismissFails: true,
    mutate: r => r.commit({ 'src.cpp': cpp('entry point', 'return 6;') }),
    reviews: ({ approved }) => [review(1, 'r', 'APPROVED', approved)],
  });
  assert.equal(final.state, 'failure');
  assert.match(final.description, /Approval from r is stale/);
});

test('report passes without fetching when approvals are on the head', async () => {
  const { final, statuses } = await run({ reviews: ({ head }) => [review(1, 'r', 'APPROVED', head)] });
  assert.equal(final.state, 'success');
  assert.deepEqual(statuses.map(s => s.state), ['pending', 'success']);
});

test('report passes merge queue entries', async () => {
  const { final, statuses } = await run({ event: 'merge_group', reviews: () => [] });
  assert.equal(statuses.length, 1);
  assert.equal(final.state, 'success');
  assert.equal(final.sha, 'queue-sha');
});

test('report evaluates stacked PRs rooted at main and skips unstacked feature-base PRs', async () => {
  const skipped = await run({ base: 'feature', reviews: ({ head }) => [review(1, 'r', 'APPROVED', head)] });
  assert.equal(skipped.statuses.length, 0);
  const stacked = await run({
    base: 'feature', stack: { base: { ref: 'main' } },
    mutate: r => r.commit({ 'src.cpp': cpp('entry point', 'return 7;') }),
    reviews: ({ approved }) => [review(1, 'r', 'APPROVED', approved)],
  });
  assert.equal(stacked.final.state, 'success');
  assert.deepEqual(stacked.dismissed, [1]);
});
