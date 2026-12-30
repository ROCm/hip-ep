/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { isDeepStrictEqual } = require('node:util');

const transformRoots = ['lib/Dialect/Hip/Transforms/', 'include/hip/Dialect/Hip/Transforms/'];
const ownersPath = join(__dirname, '../../.github/CODEOWNERS');

// Only the exact directory entries define compiler maintainers. GitHub
// independently enforces more specific CODEOWNERS rules.
function transformMaintainers(codeowners = readFileSync(ownersPath, 'utf8')) {
  const entries = new Map();
  for (const line of codeowners.split('\n')) {
    const [pattern, ...owners] = line.replace(/#.*/, '').trim().split(/\s+/);
    entries.set(pattern, owners);
  }

  let maintainers;
  for (const root of transformRoots) {
    const owners = entries.get(`/${root}`);
    if (!owners?.length || owners.some(owner => !/^@[a-z0-9-]+$/i.test(owner)))
      throw new Error(`Expected individual GitHub logins for /${root} in CODEOWNERS`);
    const logins = new Set(owners.map(owner => owner.slice(1).toLowerCase()));
    if (maintainers && !isDeepStrictEqual(maintainers, logins))
      throw new Error('Both HIP Transforms/ directories must list the same compiler maintainers in CODEOWNERS');
    maintainers = logins;
  }
  return maintainers;
}

function touchesTransforms(files) {
  return files.some(file => transformRoots.some(root =>
    file.filename.startsWith(root) || file.previous_filename?.startsWith(root)));
}

// GitHub returns reviews chronologically. Comments do not supersede a vote.
function currentApprovers(pr, reviews) {
  const approvals = new Set();
  for (const review of reviews) {
    if (review.user?.type !== 'User' || review.user.id === pr.user.id) continue;
    const login = review.user.login.toLowerCase();
    if (review.state === 'APPROVED' && review.commit_id === pr.head.sha)
      approvals.add(login);
    else if (['DISMISSED', 'CHANGES_REQUESTED', 'APPROVED'].includes(review.state))
      approvals.delete(login);
  }
  return approvals;
}

async function hasPriorIssue(github, repo, pr) {
  const body = (pr.body || '').replace(/<!--[\s\S]*?-->/g, '');
  const links = /(?:(?:^|[\s(\[])#|https:\/\/github\.com\/ROCm\/hip-ep\/issues\/)(\d+)\b/gi;
  const numbers = new Set(Array.from(body.matchAll(links), m => Number(m[1])));
  for (const issue_number of numbers) {
    try {
      const { data: issue } = await github.rest.issues.get({ ...repo, issue_number });
      const description = issue.body?.replace(/<!--[\s\S]*?-->/g, '').trim();
      if (!issue.pull_request && issue.created_at < pr.created_at && description)
        return true;
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  return false;
}

function targetsBase(pr, base) {
  return pr.base.ref === base || pr.stack?.base?.ref === base;
}

async function evaluate(github, repo, number, codeowners, base, expectedHead) {
  const params = { ...repo, pull_number: number };
  const { data: pr } = await github.rest.pulls.get(params);
  if (pr.state !== 'open' || !targetsBase(pr, base) || (expectedHead && pr.head.sha !== expectedHead))
    throw new Error('Pull request closed, retargeted or updated during review');
  const pages = { ...params, per_page: 100 };
  const files = await github.paginate(github.rest.pulls.listFiles, pages);
  // listFiles stops at 3,000 files even with pagination.
  if (files.length !== pr.changed_files)
    throw new Error('Incomplete pull request file list');
  if (!touchesTransforms(files)) return;
  const maintainers = transformMaintainers(codeowners);
  if (!await hasPriorIssue(github, repo, pr))
    return 'Link a hip-ep issue with a description created before the PR';

  const reviews = await github.paginate(github.rest.pulls.listReviews, pages);
  let maintainerApproved = false;
  let eligible = 0;
  for (const username of currentApprovers(pr, reviews)) {
    const { data } = await github.rest.repos.getCollaboratorPermissionLevel({
      ...repo, username,
    });
    if (!['write', 'maintain', 'admin'].includes(data.permission)) continue;
    eligible++;
    if (maintainers.has(username)) maintainerApproved = true;
    if (eligible >= 2 && maintainerApproved) return;
  }
  if (!maintainerApproved)
    return 'Waiting for compiler maintainer approval on the current head';
  return 'Two distinct reviewers with write access must approve the current head';
}

async function report(github, context, core, codeowners) {
  const { workflow_run: run, repository } = context.payload;
  const repo = context.repo;
  const base = repository.default_branch;
  const sha = run.head_sha;
  const status = (state, description) => github.rest.repos.createCommitStatus({
    ...repo, sha, state, description, context: 'generic-transform-review',
    target_url: `${context.serverUrl}/${repo.owner}/${repo.repo}/actions/runs/${context.runId}`,
  });
  try {
    const queued = run.event === 'merge_group';
    let numbers;
    if (queued) {
      // main's queue merges one PR per entry. The suffix is the queue base
      // SHA, not the PR head. Report on the synthetic SHA, review the PR head.
      const prefix = `gh-readonly-queue/${base}/`;
      const branch = run.head_branch?.replace(/^refs\/heads\//, '');
      const match = branch?.startsWith(prefix) &&
        /^pr-(\d+)-[0-9a-f]{40}$/.exec(branch.slice(prefix.length));
      if (!match) throw new Error('Unrecognized merge queue ref');
      numbers = [Number(match[1])];
    } else {
      // Fork workflow runs can have an empty pull_requests array. A commit
      // status is shared by every open PR with this SHA targeting main.
      const associated = await github.paginate(github.rest.repos.listPullRequestsAssociatedWithCommit, {
        ...repo, commit_sha: sha, per_page: 100,
      });
      const current = associated.filter(pr => pr.state === 'open' && pr.head.sha === sha);
      if (!current.length) throw new Error('No current pull request for this head');
      numbers = current.filter(pr => targetsBase(pr, base)).map(pr => pr.number);
      // An unstacked PR targeting another branch may later target the default
      // branch with this same SHA. Leave it unmarked until retargeted.
      if (!numbers.length) return;
    }
    await status('pending', 'Checking the issue and approvals for generic compiler pass changes');
    for (const number of numbers) {
      const reason = await evaluate(github, repo, number, codeowners, base, queued ? null : sha);
      if (reason) {
        core.notice(`PR ${number}: ${reason}`);
        await status('failure', reason);
        return;
      }
    }
    await status('success', 'Generic compiler pass review requirements satisfied or not applicable');
  } catch (error) {
    await status('error', 'Could not verify generic compiler pass reviews; see workflow log');
    throw error;
  }
}

module.exports = { report, transformMaintainers };
