import hashlib
import json
import tarfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "data" / "crosscodeeval"
ARCHIVE_PATH = DATASET_DIR / "crosscodeeval_data.tar.xz"
OUTPUT_PATH = DATASET_DIR / "repos.json"
LANGUAGES = ("python", "java", "typescript", "csharp")


def assign_split(repo_id: str) -> str:
    bucket = int(hashlib.sha256(repo_id.encode()).hexdigest(), 16) % 10
    if bucket == 0:
        return "validation"
    if bucket == 1:
        return "test"
    return "train"


def load_github_repositories(archive: tarfile.TarFile) -> dict[str, str]:
    license_map = archive.extractfile("LICENSES/project_license_map.txt")
    repositories = {}
    for line in license_map:
        github_repo = line.decode().split(maxsplit=1)[0]
        encoded_name = github_repo.replace("/", "-")
        repositories[encoded_name] = github_repo
    return repositories


def build_manifest() -> list[dict]:
    records = {}

    with tarfile.open(ARCHIVE_PATH, "r:xz") as archive:
        github_repositories = load_github_repositories(archive)

        for language in LANGUAGES:
            task_file = archive.extractfile(f"{language}/line_completion.jsonl")
            for line in task_file:
                task = json.loads(line)
                repository = task["metadata"]["repository"]
                encoded_name, commit = repository.rsplit("-", maxsplit=1)
                github_repo = github_repositories[encoded_name]

                if repository not in records:
                    records[repository] = {
                        "id": repository,
                        "github_repo": github_repo,
                        "url": f"https://github.com/{github_repo}.git",
                        "commit": commit,
                        "languages": [],
                        "task_count": 0,
                        "local_path": f"data/repos/{repository}",
                        "split": assign_split(repository),
                    }

                record = records[repository]
                if language not in record["languages"]:
                    record["languages"].append(language)
                record["task_count"] += 1

    return sorted(records.values(), key=lambda record: record["id"].lower())


def main():
    manifest = build_manifest()
    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} repositories to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
