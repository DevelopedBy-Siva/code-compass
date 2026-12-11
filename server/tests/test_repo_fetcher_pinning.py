import importlib.util
import subprocess
import sys
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

REPO_FETCHER_PATH = SERVER_ROOT / "src" / "repo_fetcher.py"
SPEC = importlib.util.spec_from_file_location("repo_fetcher_under_test", REPO_FETCHER_PATH)
repo_fetcher_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repo_fetcher_module)
RepoFetcher = repo_fetcher_module.RepoFetcher


class RepoFetcherPinningTests(unittest.TestCase):
    def test_git_refs_normalize_tags_to_commit_and_checkout_pinned_branch_head(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            origin = root / "origin.git"
            work = root / "work"
            subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
            subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)
            env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
                   "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"}
            (work / "app.py").write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(work), "add", "."], check=True, env=env)
            subprocess.run(["git", "-C", str(work), "commit", "-m", "one"], check=True, env=env, capture_output=True)
            first = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            subprocess.run(["git", "-C", str(work), "tag", "light-v1"], check=True, env=env)
            subprocess.run(
                ["git", "-C", str(work), "tag", "-a", "annotated-v1", "-m", "tag"],
                check=True,
                env=env,
            )
            subprocess.run(["git", "-C", str(work), "remote", "add", "origin", str(origin)], check=True)
            subprocess.run(["git", "-C", str(work), "push", "origin", "main", "--tags"], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"],
                check=True,
                capture_output=True,
            )

            class LocalFetcher(RepoFetcher):
                def parse_github_url(self, github_url):
                    info = super().parse_github_url(github_url)
                    info["repo_url"] = str(origin)
                    return info

            fetcher = LocalFetcher(base_dir=str(root / "clones"))
            refs = [
                "https://github.com/example/project",
                "https://github.com/example/project/tree/main",
                "https://github.com/example/project/tree/light-v1",
                "https://github.com/example/project/tree/annotated-v1",
                f"https://github.com/example/project/tree/{first}",
            ]
            resolved = [fetcher.resolve_remote_revision(url) for url in refs]
            revisions_by_ref = {
                ref: item.get("source_revision") for ref, item in zip(refs, resolved)
            }
            self.assertEqual(
                list(revisions_by_ref.values()), [first] * len(refs),
                f"Git references did not resolve to commit {first}: {revisions_by_ref}",
            )

            # Move the branch after resolution. Cloning remains pinned to the
            # earlier SHA returned for the URL.
            (work / "app.py").write_text("value = 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(work), "commit", "-am", "two"], check=True, env=env, capture_output=True)
            subprocess.run(["git", "-C", str(work), "push", "origin", "main"], check=True, capture_output=True)
            clone = fetcher.clone_repository(refs[0], expected_commit=first)
            self.assertEqual(clone["source_revision"], first)
            head = subprocess.run(["git", "-C", clone["local_path"], "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            self.assertEqual(head, first)

    def test_commit_url_fetches_and_checks_out_exact_revision_without_fallback(self):
        commit = "17e302a100de3316c796c695c25382371cd573c2"
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            stdout = commit if command[-2:] == ["rev-parse", "HEAD"] else ""
            return subprocess.CompletedProcess(command, 0, stdout, "")

        with tempfile.TemporaryDirectory() as directory:
            fetcher = RepoFetcher(base_dir=directory)
            with patch.object(repo_fetcher_module.subprocess, "run", side_effect=fake_run):
                result = fetcher.clone_repository(
                    f"https://github.com/documenso/documenso/tree/{commit}"
                )

        self.assertEqual(result["source_revision"], commit)
        self.assertIn(
            ["git", "-C", result["local_path"], "fetch", "--depth", "1", "origin", commit],
            calls,
        )
        self.assertIn(
            ["git", "-C", result["local_path"], "checkout", "--detach", "FETCH_HEAD"],
            calls,
        )
        self.assertFalse(any("clone" in command for command in calls))
        self.assertEqual(len(calls), 5)

    def test_commit_fetch_failure_does_not_fall_back_to_a_branch(self):
        commit = "17e302a100de3316c796c695c25382371cd573c2"
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(
                command,
                1 if "fetch" in command else 0,
                "",
                "fetch failed" if "fetch" in command else "",
            )

        with tempfile.TemporaryDirectory() as directory:
            fetcher = RepoFetcher(base_dir=directory)
            with patch.object(repo_fetcher_module.subprocess, "run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "fetch failed"):
                    fetcher.clone_repository(
                        f"https://github.com/documenso/documenso/tree/{commit}"
                    )

        self.assertEqual(len(calls), 3)
        self.assertIn(commit, calls[-1])
        self.assertFalse(any("clone" in command for command in calls))


if __name__ == "__main__":
    unittest.main()
