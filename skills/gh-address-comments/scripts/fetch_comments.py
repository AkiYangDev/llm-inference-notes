#!/usr/bin/env python3
# Modified for llm-inference-notes. See ../ATTRIBUTION.md for changes and upstream attribution.
"""
Fetch all PR conversation comments + reviews + review threads (inline threads)
for the PR associated with the current git branch, by shelling out to:

  gh api graphql

Requires:
  - `gh auth login` already set up
  - current branch has an associated (open) PR

Usage:
  python fetch_comments.py > pr_comments.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from urllib.parse import urlsplit
from typing import Any

QUERY = """\
query(
  $owner: String!,
  $repo: String!,
  $number: Int!,
  $commentsCursor: String,
  $reviewsCursor: String,
  $threadsCursor: String
) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      number
      url
      title
      state

      # Top-level "Conversation" comments (issue comments on the PR)
      comments(first: 100, after: $commentsCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          body
          createdAt
          updatedAt
          author { login }
        }
      }

      # Review submissions (Approve / Request changes / Comment), with body if present
      reviews(first: 100, after: $reviewsCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          state
          body
          submittedAt
          author { login }
        }
      }

      # Inline review threads (grouped), includes resolved state
      reviewThreads(first: 100, after: $threadsCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          diffSide
          startLine
          startDiffSide
          originalLine
          originalStartLine
          resolvedBy { login }
          comments(first: 100) {\n            pageInfo { hasNextPage endCursor }
            nodes {
              id
              body
              createdAt
              updatedAt
              author { login }
            }
          }
        }
      }
    }
  }
}
"""


THREAD_QUERY = """
query($id: ID!, $after: String!) {
  node(id: $id) {
    ... on PullRequestReviewThread {
      comments(first: 100, after: $after) {
        pageInfo { hasNextPage endCursor }
        nodes { id body createdAt updatedAt author { login } }
      }
    }
  }
}
"""


def _run(cmd: list[str], stdin: str | None = None) -> str:
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{p.stderr}")
    return p.stdout


def _run_json(cmd: list[str], stdin: str | None = None) -> dict[str, Any]:
    out = _run(cmd, stdin=stdin)
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to parse JSON from command output: {e}\nRaw:\n{out}") from e


def _ensure_gh_authenticated() -> None:
    try:
        _run(["gh", "auth", "status"])
    except RuntimeError:
        print("run `gh auth login` to authenticate the GitHub CLI", file=sys.stderr)
        raise RuntimeError("gh auth status failed; run `gh auth login` to authenticate the GitHub CLI") from None


def gh_pr_view_json(fields: str) -> dict[str, Any]:
    # fields is a comma-separated list like: "number,url"
    return _run_json(["gh", "pr", "view", "--json", fields])


def get_current_pr_ref() -> tuple[str, str, int]:
    """
    Resolve the PR for the current branch (whatever gh considers associated).
    The PR belongs to the base repository, even when the head is a fork.
    """
    pr = gh_pr_view_json("number,url")
    owner, repo, kind, number = urlsplit(pr["url"]).path.strip("/").split("/")[-4:]
    if kind != "pull" or int(number) != pr["number"]:
        raise ValueError("unexpected PR URL")
    return owner, repo, int(number)


def gh_api_graphql(
    owner: str,
    repo: str,
    number: int,
    comments_cursor: str | None = None,
    reviews_cursor: str | None = None,
    threads_cursor: str | None = None,
) -> dict[str, Any]:
    """
    Call `gh api graphql` using -F variables, avoiding JSON blobs with nulls.
    Query is passed via stdin using query=@- to avoid shell newline/quoting issues.
    """
    cmd = [
        "gh",
        "api",
        "graphql",
        "-F",
        "query=@-",
        "-F",
        f"owner={owner}",
        "-F",
        f"repo={repo}",
        "-F",
        f"number={number}",
    ]
    if comments_cursor:
        cmd += ["-F", f"commentsCursor={comments_cursor}"]
    if reviews_cursor:
        cmd += ["-F", f"reviewsCursor={reviews_cursor}"]
    if threads_cursor:
        cmd += ["-F", f"threadsCursor={threads_cursor}"]

    return _run_json(cmd, stdin=QUERY)


def fetch_all(owner: str, repo: str, number: int) -> dict[str, Any]:
    conversation_comments: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    review_threads: list[dict[str, Any]] = []

    cursors = dict(comments=None, reviews=None, reviewThreads=None)
    outputs = dict(comments=conversation_comments, reviews=reviews, reviewThreads=review_threads)
    pr_meta = None
    while cursors:
        payload = gh_api_graphql(owner, repo, number, cursors.get("comments"),
                                 cursors.get("reviews"), cursors.get("reviewThreads"))
        if payload.get("errors"):
            raise RuntimeError(json.dumps(payload["errors"]))
        pr = payload["data"]["repository"]["pullRequest"]
        if pr_meta is None:
            pr_meta = dict(number=pr["number"], url=pr["url"], title=pr["title"],
                           state=pr["state"], owner=owner, repo=repo)
        for key in list(cursors):
            page = pr[key]
            outputs[key].extend(page.get("nodes") or [])
            info = page["pageInfo"]
            if not info["hasNextPage"]:
                del cursors[key]
            else:
                cursor = info["endCursor"]
                if not cursor or cursor == cursors[key]:
                    raise ValueError(f"pagination stalled for {key}")
                cursors[key] = cursor

    for thread in review_threads:
        comments = thread["comments"]
        while comments["pageInfo"]["hasNextPage"]:
            after = comments["pageInfo"]["endCursor"]
            payload = _run_json(["gh", "api", "graphql", "-F", "query=@-",
                                 "-f", "id="+thread["id"], "-f", "after="+after],
                                stdin=THREAD_QUERY)
            if payload.get("errors"):
                raise RuntimeError(json.dumps(payload["errors"]))
            more = payload["data"]["node"]["comments"]
            comments["nodes"].extend(more["nodes"])
            comments["pageInfo"] = more["pageInfo"]
            if more["pageInfo"]["hasNextPage"] and more["pageInfo"]["endCursor"] == after:
                raise ValueError("thread pagination stalled")

    assert pr_meta is not None
    return {
        "pull_request": pr_meta,
        "conversation_comments": conversation_comments,
        "reviews": reviews,
        "review_threads": review_threads,
    }


def main() -> None:
    _ensure_gh_authenticated()
    owner, repo, number = get_current_pr_ref()
    result = fetch_all(owner, repo, number)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
