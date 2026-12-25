"""Leak scanner: blocks secrets, cloud identifiers and (locally) employer-specific terms.

Two layers:
1. Generic patterns (this file, public): API keys, private keys, cloud
   service accounts, bucket URIs, hosted-service URLs, stray emails.
2. A private denylist in `.leak-denylist` (gitignored, never published):
   one regex per line, matched case-insensitively. Lines starting with
   "(?-i)" are case-sensitive. CI has no denylist; the pre-commit hook does.

Usage:
  python tools/leak_scan.py            # scan all tracked + new files
  python tools/leak_scan.py --staged   # scan staged files (pre-commit hook)
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "data", "artifacts", "node_modules", "__pycache__"}
SKIP_SUFFIX = {".parquet", ".png", ".jpg", ".ico", ".pkl", ".joblib", ".woff2", ".xlsx"}
ALLOWED_URLS = {"https://retail-ai-portfolio-7lqwqoyzma-uc.a.run.app"}  # this project's own public demo
ALLOWED_EMAILS = {"abmishra@umich.edu", "noreply@anthropic.com"}

GENERIC = {
    "google_api_key": r"AIza[0-9A-Za-z_\-]{35}",
    "openai_key": r"sk-[A-Za-z0-9]{32,}",
    "hf_token": r"hf_[A-Za-z0-9]{30,}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "service_account": r"[a-z0-9\-]+@[a-z0-9\-]+\.iam\.gserviceaccount\.com",
    "compute_sa": r"\d{6,}-compute@developer\.gserviceaccount\.com",
    "bucket_uri": r"gs://[a-z0-9][a-z0-9_\-.]{2,}",
    "cloud_run_url": r"https://[a-z0-9\-]+\.(?:[a-z0-9\-]+\.)?run\.app",
    "bigquery_table": r"`[a-z][a-z0-9\-]{4,}\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+`",
}
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def _files(staged: bool) -> list[Path]:
    if staged:
        out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                             cwd=ROOT, capture_output=True, text=True).stdout
    else:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, text=True).stdout
    paths = []
    for line in out.splitlines():
        p = ROOT / line
        if p.is_file() and p.suffix.lower() not in SKIP_SUFFIX and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            paths.append(p)
    return paths


def _denylist() -> list[re.Pattern]:
    f = ROOT / ".leak-denylist"
    if not f.exists():
        return []
    pats = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pats.append(re.compile(line[5:]) if line.startswith("(?-i)") else re.compile(line, re.I))
    return pats


def scan(staged: bool = False) -> list[str]:
    generic = {k: re.compile(v) for k, v in GENERIC.items()}
    deny = _denylist()
    hits = []
    for p in _files(staged):
        rel = p.relative_to(ROOT).as_posix()
        if rel in ("tools/leak_scan.py", ".leak-denylist"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for name, rx in generic.items():
                if any(m.group(0) not in ALLOWED_URLS for m in rx.finditer(line)):
                    hits.append(f"{rel}:{n}: [{name}] {line.strip()[:120]}")
            for e in EMAIL.findall(line):
                if e.lower() not in ALLOWED_EMAILS and not e.lower().endswith(("@example.com", "@users.noreply.github.com")):
                    hits.append(f"{rel}:{n}: [email] {e}")
            for rx in deny:
                if rx.search(line):
                    hits.append(f"{rel}:{n}: [private-denylist] {rx.pattern}")
    return hits


def main() -> int:
    staged = "--staged" in sys.argv
    hits = scan(staged)
    deny = "on" if (ROOT / ".leak-denylist").exists() else "off (no .leak-denylist)"
    if hits:
        print(f"LEAK SCAN FAILED ({len(hits)} hits, private denylist {deny}):")
        print("\n".join(hits[:200]))
        return 1
    print(f"leak scan clean (private denylist {deny})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
