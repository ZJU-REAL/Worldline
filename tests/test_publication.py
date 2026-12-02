from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from worldline.publication import check_public_sources, scan_source


class PublicationTest(unittest.TestCase):
    def test_public_sources_loopback_and_reserved_examples_are_allowed(self):
        for value in (
            "https://github.com/org/repository",
            "https://arxiv.org/abs/1234.56789",
            "http://127.0.0.1:8000/v1",
            "http://localhost:8080",
            "https://model-service.example/v1",
            "http://{host}:{port}/mcp",
        ):
            with self.subTest(value=value):
                self.assertEqual(scan_source("README.md", value), [])

    def test_deployment_hosts_and_personal_paths_are_reported_without_echoing_them(self):
        endpoint = "https" + "://" + "deployment.team.internal/auth"
        path = "/ho" + "me/" + "developer/workspace"
        findings = scan_source("docs/setup.md", endpoint + "\n" + path)
        self.assertEqual([finding.line for finding in findings], [1, 2])
        self.assertNotIn(endpoint, repr(findings))
        self.assertNotIn(path, repr(findings))

    def test_credentials_are_rejected_in_docs_but_invalid_url_tests_can_use_fixtures(self):
        value = "https" + "://" + "user:fixture@model-service.example/v1"
        self.assertEqual(scan_source("docs/setup.md", value)[0].rule, "credentials in URL")
        self.assertEqual(scan_source("tests/test_endpoint.py", value), [])

    def test_check_uses_tracked_files_and_skips_external_submodules(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "README.md").write_text("https" + "://" + "deployment.team.internal")
            (root / "untracked.md").write_text("https" + "://" + "other.team.internal")
            entries = b"100644 abc 0\tREADME.md\0" + b"160000 def 0\tthird_party/external\0"
            with patch("worldline.publication.subprocess.check_output", return_value=entries):
                findings = check_public_sources(root)
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0].path, "README.md")
