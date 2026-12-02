"""Check tracked source for unintended deployment URLs and machine paths."""

from __future__ import annotations

import ipaddress
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


PUBLIC_HOSTS = frozenset(
    {
        "github.com",
        "arxiv.org",
        "cdn.playwright.dev",
        "embodiedbench.github.io",
        "robocasa.ai",
        "robodojo-benchmark.com",
    }
)
URL = re.compile(r"https?://[^\s<>\"'`\\)]+")
MACHINE_PATH = re.compile(r"/(?:home|mnt|data/project)/[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class PublicationFinding:
    path: str
    line: int
    rule: str


def scan_source(path: str, text: str) -> list[PublicationFinding]:
    findings = []
    for number, line in enumerate(text.splitlines(), 1):
        if MACHINE_PATH.search(line):
            findings.append(PublicationFinding(path, number, "machine-specific path"))
        for match in URL.finditer(line):
            try:
                parsed = urlsplit(match.group().rstrip(".,;"))
                host = parsed.hostname
            except ValueError:
                findings.append(PublicationFinding(path, number, "unreviewed URL"))
                continue
            if not host or any(char in host for char in "{}"):
                continue
            if (parsed.username or parsed.password) and not path.startswith("tests/"):
                findings.append(PublicationFinding(path, number, "credentials in URL"))
            if host in PUBLIC_HOSTS or host in {"localhost", "example.org", "example.com"}:
                continue
            if host.endswith((".example", ".invalid", ".test", ".localhost")):
                continue
            if path.startswith("tests/") and host == "service":
                continue
            try:
                address = ipaddress.ip_address(host)
                if address.is_loopback or address.is_unspecified:
                    continue
            except ValueError:
                pass
            findings.append(PublicationFinding(path, number, "unreviewed service address"))
    return findings


def check_public_sources(root: Path) -> list[PublicationFinding]:
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).split(b"\0")
    findings = []
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        if metadata.split()[0] == b"160000":
            continue
        path = raw_path.decode()
        file = root / path
        if file.is_symlink() or not file.is_file():
            continue
        raw = file.read_bytes()
        if b"\0" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(scan_source(path, text))
    return findings
