"""Check out every ContextBench base commit for a repo and register it in repos.json.

Usage: python scripts/build_contextbench_repos.py [--repo django/django] [--subset full|verified]
       [--offset N] [--limit N]

Commits are processed in sorted order; use --offset/--limit to run in batches.
"""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
CONTEXTBENCH_DIR = ROOT_DIR / "data" / "contextbench"
REPOS_DIR = ROOT_DIR / "data" / "repos"
MANIFEST_PATH = ROOT_DIR / "data" / "sherpa" / "repos.json"
# tests/ is indexed: ~6% of ContextBench gold context lives there
DEFAULT_IGNORE = [
    "docs",
    "examples",
    "performance",
    "benchmarks",
    "setup.py",
    "noxfile.py",
    "conftest.py",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="django/django")
    parser.add_argument("--subset", default="full", choices=["full", "verified"])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_parquet(CONTEXTBENCH_DIR / f"{args.subset}.parquet")
    tasks = df[df.repo == args.repo]
    owner, name = args.repo.split("/")
    mirror = REPOS_DIR / f"_{owner}-mirror"
    if not mirror.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", tasks.repo_url.iloc[0], str(mirror)],
            check=True,
        )

    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {record["id"]: record for record in records}

    groups = list(tasks.groupby("base_commit"))
    end = None if args.limit is None else args.offset + args.limit
    for commit, group in groups[args.offset : end]:
        repo_id = f"{owner}-{name}-{commit[:7]}"
        local_path = REPOS_DIR / repo_id
        if not local_path.exists():
            subprocess.run(
                ["git", "-C", str(mirror), "worktree", "add", "--detach", str(local_path), commit],
                check=True,
                capture_output=True,
            )
        by_id[repo_id] = {
            "id": repo_id,
            "github_repo": args.repo,
            "url": tasks.repo_url.iloc[0],
            "commit": commit,
            "languages": [group.language.iloc[0]],
            "local_path": str(local_path.relative_to(ROOT_DIR)),
            "ignore_list": DEFAULT_IGNORE,
            "contextbench_instance_ids": sorted(group.instance_id),
            "original_instance_ids": sorted(group.original_inst_id),
        }
        MANIFEST_PATH.write_text(
            json.dumps(list(by_id.values()), indent=2) + "\n", encoding="utf-8"
        )
        print(repo_id, ", ".join(sorted(group.original_inst_id)), flush=True)

    print(f"{len(groups[args.offset : end])} of {len(groups)} commits registered in {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
