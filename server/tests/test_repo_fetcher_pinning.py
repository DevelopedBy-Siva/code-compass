import importlib.util
import subprocess
import sys
import tempfile
import unittest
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
