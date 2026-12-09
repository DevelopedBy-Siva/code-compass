import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse


SUPPORTED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".cxx",
    ".hpp",
    ".hh",
    ".y",
    ".test",
    ".tcl",
    ".md",
    ".mdx",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".sh",
    ".css",
    ".html",
    ".prisma",
}

# Extensionless / templated files that matter for a repo even though their
# suffix (".in", no suffix, etc.) isn't a language extension on its own.
SUPPORTED_FILENAMES = {
    ".env.example",
    "Dockerfile",
}

# Suffixes matched in addition to SUPPORTED_EXTENSIONS, for files like
# "sqlite.h.in" or "Makefile.in" where the *last* suffix (".in") is a
# build-template marker rather than the real language.
SUPPORTED_TEMPLATE_SUFFIXES = {
    ".in",
}

IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lockb",
}

IGNORED_DIRS = {
    ".agents",
    ".cache",
    ".git",
    ".mypy_cache",
    ".next",
    ".opencode",
    ".parcel-cache",
    ".pytest_cache",
    ".ruff_cache",
    ".turbo",
    ".vite",
    "dist",
    "build",
    "coverage",
    "logs",
    "node_modules",
    "tmp",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
}

MAX_FILE_SIZE_BYTES = 400_000


class RepoFetcher:
    def __init__(self, base_dir: str = None):
        repo_cache_dir = base_dir or os.getenv(
            "REPO_CACHE_DIR",
            "/opt/ml/codecompass/repos",
        )
        self.base_dir = Path(repo_cache_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def parse_github_url(self, github_url: str) -> dict:
        parsed = urlparse(github_url)
        path = parsed.path.rstrip("/")
        if parsed.netloc not in {"github.com", "www.github.com"}:
            raise ValueError("Only github.com URLs are supported")

        parts = [part for part in path.split("/") if part]
        if len(parts) < 2:
            raise ValueError("GitHub URL must include owner and repository name")

        owner = parts[0]
        repo = parts[1].removesuffix(".git")
        branch = "main"

        if len(parts) >= 4 and parts[2] in {"tree", "blob"}:
            branch = parts[3]

        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", f"{owner}-{repo}")
        repo_url = f"https://github.com/{owner}/{repo}"
        return {
            "owner": owner,
            "repo": repo,
            "branch": branch,
            "slug": slug,
            "repo_url": repo_url,
        }

    def clone_repository(self, github_url: str) -> dict:
        info = self.parse_github_url(github_url)
        target_dir = self.base_dir / info["slug"]

        if target_dir.exists():
            shutil.rmtree(target_dir)

        if re.fullmatch(r"[0-9a-f]{40}", info["branch"], flags=re.IGNORECASE):
            target_dir.mkdir(parents=True)
            commands = (
                ["git", "-C", str(target_dir), "init"],
                [
                    "git",
                    "-C",
                    str(target_dir),
                    "remote",
                    "add",
                    "origin",
                    info["repo_url"],
                ],
                [
                    "git",
                    "-C",
                    str(target_dir),
                    "fetch",
                    "--depth",
                    "1",
                    "origin",
                    info["branch"],
                ],
                [
                    "git",
                    "-C",
                    str(target_dir),
                    "checkout",
                    "--detach",
                    "FETCH_HEAD",
                ],
            )
            for command in commands:
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode != 0:
                    raise RuntimeError(
                        result.stderr.strip() or "Failed to fetch pinned commit"
                    )
        else:
            clone_cmd = [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                info["branch"],
                info["repo_url"],
                str(target_dir),
            ]

            result = subprocess.run(clone_cmd, capture_output=True, text=True)
            if result.returncode != 0 and info["branch"] != "main":
                info["branch"] = "main"
                clone_cmd[5] = "main"
                result = subprocess.run(clone_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                default_branch = self._resolve_default_branch(info["repo_url"])
                if default_branch and default_branch != info["branch"]:
                    info["branch"] = default_branch
                    clone_cmd[5] = default_branch
                    result = subprocess.run(clone_cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or "Failed to clone repository")

        revision_result = subprocess.run(
            ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        source_revision = (
            revision_result.stdout.strip()
            if revision_result.returncode == 0
            else None
        )
        if (
            re.fullmatch(r"[0-9a-f]{40}", info["branch"], flags=re.IGNORECASE)
            and source_revision
            and source_revision.lower() != info["branch"].lower()
        ):
            raise RuntimeError("Checked out revision does not match pinned commit")
        return {
            **info,
            "local_path": str(target_dir),
            "source_revision": source_revision,
        }

    def _resolve_default_branch(self, github_url: str) -> str | None:
        result = subprocess.run(
            ["git", "ls-remote", "--symref", github_url, "HEAD"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None

        for line in result.stdout.splitlines():
            if line.startswith("ref: ") and "\tHEAD" in line:
                ref = line.split("\t", 1)[0].removeprefix("ref: ").strip()
                if ref.startswith("refs/heads/"):
                    return ref.removeprefix("refs/heads/")
        return None

    def cleanup_repository(self, repo_path: str):
        target = Path(repo_path)
        if target.exists():
            shutil.rmtree(target)

    def iter_source_files(self, repo_path: str, profile: Optional[dict] = None):
        root = Path(repo_path)
        counts = {
            "files_scanned": 0,
            "files_included": 0,
            "files_skipped": 0,
            "skipped_ignored_directory": 0,
            "skipped_ignored_filename": 0,
            "skipped_unsupported_type": 0,
            "skipped_oversized": 0,
        }
        for dirpath, dirnames, filenames in os.walk(root):
            pruned = [d for d in dirnames if d in IGNORED_DIRS]
            if pruned:
                dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
                counts["files_scanned"] += len(pruned)
                counts["files_skipped"] += len(pruned)
                counts["skipped_ignored_directory"] += len(pruned)
            for filename in filenames:
                file_path = Path(dirpath) / filename
                counts["files_scanned"] += 1
                if filename in IGNORED_FILENAMES:
                    counts["files_skipped"] += 1
                    counts["skipped_ignored_filename"] += 1
                    continue
                suffix = file_path.suffix.lower()
                if (
                    suffix not in SUPPORTED_EXTENSIONS
                    and suffix not in SUPPORTED_TEMPLATE_SUFFIXES
                    and filename not in SUPPORTED_FILENAMES
                ):
                    counts["files_skipped"] += 1
                    counts["skipped_unsupported_type"] += 1
                    continue
                if file_path.stat().st_size > MAX_FILE_SIZE_BYTES:
                    counts["files_skipped"] += 1
                    counts["skipped_oversized"] += 1
                    continue
                counts["files_included"] += 1
                yield file_path
        if profile is not None:
            profile.update(counts)
