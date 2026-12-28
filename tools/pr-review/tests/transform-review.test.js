/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

const assert = require('node:assert/strict');
const test = require('node:test');
const { report, transformMaintainers } = require('../transform-review.js');

const pass = 'lib/Dialect/Hip/Transforms/Pipelines.cpp';
const header = 'include/hip/Dialect/Hip/Transforms/Passes.td';
const frontend = 'lib/Conversion/OnnxToHip/Add.cpp';
const vote = (login, state = 'APPROVED', commit_id = 'head', type = 'User') =>
  ({ user: { login, id: login, type }, state, commit_id });
const lead = vote('Lead');
const peer = vote('peer');
const owners = `
# Generic compiler passes
/lib/Dialect/Hip/Transforms/          @lead @BACKUP  # implementation
/include/hip/Dialect/Hip/Transforms/  @backup @Lead
/lib/Dialect/Hip/Transforms/*RocMlir* @lead @specialist
`;

// Mock the REST boundary, including the SHA and context GitHub will require.
async function check({
  files = [{ filename: pass }], changed_files = files.length,
  reviews = [lead, peer], codeowners = owners, author = 'author',
  body = 'Fixes #42', issue = {}, permissions = {},
  event = 'pull_request', branch = 'topic', expectedError,
  base = 'main', stack = null, extraPRs = [],
} = {}) {
  const sha = event === 'merge_group' ? 'queue' : 'head';
  const pr = {
    number: 123, state: 'open', base: { ref: base }, head: { sha: 'head' },
    stack, user: { id: author, login: author }, changed_files, body, created_at: '2026-02-01',
  };
  const statuses = [];
  const github = {
    paginate: async (method, params) => method(params),
    rest: {
      repos: {
        listPullRequestsAssociatedWithCommit: () => [...extraPRs, pr],
        getCollaboratorPermissionLevel: ({ username }) =>
          ({ data: { permission: permissions[username] || 'write' } }),
        createCommitStatus: status => statuses.push(status),
      },
      pulls: {
        get: ({ pull_number }) => {
          assert.equal(pull_number, pr.number);
          return { data: pr };
        },
        listFiles: () => files,
        listReviews: () => reviews,
      },
      issues: {
        get: ({ issue_number }) => {
          if (issue_number !== 42) throw Object.assign(new Error('missing'), { status: 404 });
          return { data: { body: 'Reproducer', created_at: '2026-01-01', ...issue } };
        },
      },
    },
  };
  const context = {
    repo: { owner: 'ROCm', repo: 'hip-ep' },
    payload: {
      repository: { default_branch: 'main' },
      workflow_run: { head_sha: sha, head_branch: branch, event },
    },
  };
  const result = report(github, context, { notice() {} }, codeowners);
  if (expectedError) await assert.rejects(result, expectedError);
  else await result;
  if (!statuses.length) return 'skipped';
  if (statuses.length === 1) {
    // Invalid queue refs fail before a PR is selected for evaluation.
    assert.equal(statuses[0].state, 'error');
  } else {
    assert.equal(statuses.length, 2);
    assert.equal(statuses[0].state, 'pending');
  }
  for (const status of statuses) {
    assert.equal(status.sha, sha);
    assert.equal(status.context, 'generic-transform-review');
  }
  return statuses.at(-1).state;
}

test('unstacked non-default-branch PRs post no status until retargeted', async () => {
  for (const event of ['pull_request', 'pull_request_review']) {
    assert.equal(await check({ base: 'feature', event }), 'skipped');
  }
  // Retargeting can leave the head commit unchanged. It still needs review.
  assert.equal(await check({ base: 'main', reviews: [peer] }), 'failure');
});

test('stacked PRs rooted at the default branch are evaluated on PR and merge_group', async () => {
  const stack = { base: { ref: 'main' } };
  assert.equal(await check({ base: 'feature', stack, reviews: [lead, peer] }), 'success');
  assert.equal(await check({ base: 'feature', stack, reviews: [peer] }), 'failure');
  const branch = `gh-readonly-queue/main/pr-123-${'a'.repeat(40)}`;
  assert.equal(await check({ base: 'feature', stack, event: 'merge_group', branch }), 'success');
  // Stacks rooted at another branch stay skipped.
  assert.equal(await check({ base: 'feature', stack: { base: { ref: 'release/1.0' } } }), 'skipped');
});

test('a stacked PR sharing a head with a default-branch PR does not suppress review', async () => {
  const stacked = { number: 456, state: 'open', base: { ref: 'feature' }, head: { sha: 'head' } };
  assert.equal(await check({ extraPRs: [stacked], reviews: [peer] }), 'failure');
});

test('frontend-only and unrelated PRs need no extra approval, issue or configuration', async () => {
  const files = [frontend, 'lib/Conversion/GgmlToHip/Add.cpp', 'CONTRIBUTING.md']
    .map(filename => ({ filename }));
  assert.equal(await check({ files, reviews: [], body: '', codeowners: '' }), 'success');
});

test('mixed PRs, deletions and renames out of either tree are covered', async () => {
  for (const file of [
    { filename: header }, { filename: pass, status: 'removed' },
    { filename: 'other.cpp', previous_filename: pass },
  ]) {
    assert.equal(await check({ files: [{ filename: frontend }, file], reviews: [] }), 'failure');
  }
});

test('require a prior, described repository issue, not a PR or template comment', async () => {
  for (const body of ['', '<!-- #42 -->', '42', 'other/repo#42', '#99'])
    assert.equal(await check({ body }), 'failure');
  for (const issue of [{ pull_request: {} }, { body: '<!-- prompt -->' }, { created_at: '2026-03-01' }])
    assert.equal(await check({ issue }), 'failure');
  assert.equal(await check({ body: '#99 and https://github.com/ROCm/hip-ep/issues/42' }), 'success');
});

test('the repository CODEOWNERS defines a shared compiler maintainer list', () => {
  assert.ok(transformMaintainers().size >= 2, 'maintainer authors need another maintainer');
});

test('missing, empty, unsupported or inconsistent directory owners fail closed', async () => {
  for (const codeowners of [
    '', '/lib/Dialect/Hip/Transforms/ @lead',
    owners.replace('@backup @Lead', ''),
    owners.replace('@backup @Lead', '@org/team'),
    owners.replace('@backup @Lead', '@other @lead'),
  ]) {
    assert.equal(await check({ codeowners, expectedError: /CODEOWNERS/ }), 'error');
  }
});

test('specialized file ownership alone does not confer compiler maintainer status', async () => {
  assert.deepEqual(transformMaintainers(owners), new Set(['lead', 'backup']));
  const files = [{ filename: 'lib/Dialect/Hip/Transforms/FuseRocMlirAnchor.cpp' }];
  assert.equal(await check({ files, reviews: [vote('specialist'), peer] }), 'failure');
  assert.equal(await check({ files, reviews: [vote('specialist'), lead] }), 'success');
});

test('any compiler maintainer can approve, but only with write access', async () => {
  const reviews = [peer, vote('other'), vote('Backup')];
  assert.equal(await check({ reviews }), 'success');
  assert.equal(await check({ reviews, permissions: { backup: 'read' } }), 'failure');
  assert.equal(await check({ reviews: [vote('backup'), vote('BACKUP')] }), 'failure');
});

test('two current eligible approvals must include a maintainer', async () => {
  for (const reviews of [
    [peer, vote('other')], [lead, lead], [lead, vote('author')],
    [lead, vote('bot', 'APPROVED', 'head', 'Bot')], [lead, vote('peer', 'APPROVED', 'old')],
    [lead, peer, vote('peer', 'DISMISSED')], [lead, peer, vote('Lead', 'CHANGES_REQUESTED')],
  ]) {
    assert.equal(await check({ reviews, event: 'pull_request_review' }), 'failure');
  }
  assert.equal(await check({ permissions: { peer: 'read' } }), 'failure');
  assert.equal(await check({ reviews: [lead, peer, vote('peer', 'COMMENTED')] }), 'success');
});

test('maintainer authors need another maintainer among two independent approvals', async () => {
  const author = 'Lead';
  assert.equal(await check({ author, reviews: [lead, peer, vote('other')] }), 'failure');
  assert.equal(await check({ author, reviews: [lead, vote('backup')] }), 'failure');
  assert.equal(await check({ author, reviews: [peer, vote('backup')] }), 'success');
});

test('queue rechecks the PR and reports on the synthetic SHA; errors fail closed', async () => {
  const event = 'merge_group';
  const branch = `gh-readonly-queue/main/pr-123-${'a'.repeat(40)}`;
  assert.equal(await check({ event, branch, reviews: [vote('backup'), peer] }), 'success');
  assert.equal(await check({ event, branch, author: 'Lead', reviews: [peer, vote('other')] }), 'failure');
  assert.equal(await check({ event, branch, reviews: [peer] }), 'failure');
  assert.equal(await check({ event, expectedError: /Unrecognized/ }), 'error');
  assert.equal(await check({ changed_files: 3001, expectedError: /Incomplete/ }), 'error');
});
