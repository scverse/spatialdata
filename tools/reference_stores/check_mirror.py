"""Compare the published reference stores with the committed ones.

The committed ``tests/data/reference_stores/`` folder is the source of truth; the copy at
``generate.PUBLIC_URL`` is a mirror, uploaded from spatialdata-integration-testing. This script
downloads the published ``manifest.json`` and every file the committed ``manifest.json`` lists, and
reports what is missing or differs. The "Reference stores mirror" workflow runs it twice a month.

With ``--published-unchanged``, it checks only that the committed folder keeps every published
zip and ``requirements.txt`` unchanged, from the published ``manifest.json``. New, not yet published
files are fine. The workflow runs this on pull requests, which can add stores but must not change
published ones.

Usage, from the repository root (needs only the standard library and access to the public URL)::

    python tools/reference_stores/check_mirror.py [--url URL] [--report report.md]
    python tools/reference_stores/check_mirror.py --published-unchanged

Exits with 1 if the check fails, after printing the report (and writing it to ``--report``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import generate  # this script's folder is on sys.path when it is run as a script

USER_AGENT = "spatialdata-reference-stores-mirror-check"
TIMEOUT_SECONDS = 60


def fetch(url: str) -> bytes | None:
    """Return the body at ``url``, or ``None`` if it doesn't exist (HTTP 403 or 404)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body: bytes = response.read()
            return body
    except urllib.error.HTTPError as error:
        if error.code in {403, 404}:  # S3 answers 403 for a missing key without list permission
            return None
        raise


def compare(url: str) -> list[str]:
    """Return the differences between the mirror at ``url`` and the committed folder."""
    url = url.rstrip("/") + "/"
    local_manifest_bytes = (generate.STORES / generate.MANIFEST).read_bytes()
    local_files: dict[str, dict[str, object]] = json.loads(local_manifest_bytes)["files"]
    problems: list[str] = []

    remote_manifest_bytes = fetch(url + generate.MANIFEST)
    if remote_manifest_bytes is None:
        problems.append(f"`{generate.MANIFEST}` is not published")
    elif remote_manifest_bytes != local_manifest_bytes:
        remote_files: dict[str, object] = json.loads(remote_manifest_bytes).get("files", {})
        problems.append(f"`{generate.MANIFEST}` differs from the committed one")
        problems += [
            f"`{path}` is published but no longer committed"
            for path in sorted(remote_files.keys() - local_files.keys())
        ]

    for path, entry in sorted(local_files.items()):
        body = fetch(url + path)
        if body is None:
            problems.append(f"`{path}` is not published")
        elif hashlib.sha256(body).hexdigest() != entry["sha256"]:
            problems.append(f"`{path}` differs: sha256 {hashlib.sha256(body).hexdigest()}, committed {entry['sha256']}")
    return problems


def is_write_once(path: str) -> bool:
    """Published zips and ``requirements.txt`` files are never replaced."""
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".zip") or name == "requirements.txt"


def compare_published(url: str) -> list[str]:
    """Return the published write-once files that the committed folder changes or no longer has."""
    remote_manifest_bytes = fetch(url.rstrip("/") + "/" + generate.MANIFEST)
    if remote_manifest_bytes is None:
        return []  # nothing published yet
    remote_files: dict[str, dict[str, object]] = json.loads(remote_manifest_bytes).get("files", {})
    local_files: dict[str, dict[str, object]] = json.loads((generate.STORES / generate.MANIFEST).read_bytes())["files"]
    problems = []
    for path, entry in sorted(remote_files.items()):
        if not is_write_once(path):
            continue
        if path not in local_files:
            problems.append(f"`{path}` is published but no longer committed")
        elif local_files[path]["sha256"] != entry["sha256"]:
            problems.append(
                f"`{path}` is published with sha256 {entry['sha256']}, committed {local_files[path]['sha256']}"
            )
    return problems


def report(url: str, problems: list[str]) -> str:
    """Return the Markdown report of a comparison."""
    if not problems:
        return f"The reference stores at {url} match the committed ones.\n"
    lines = [
        f"The reference stores at {url} differ from the committed ones in "
        "[`tests/data/reference_stores/`](https://github.com/scverse/spatialdata/tree/main/tests/data/reference_stores):",
        "",
        *(f"- {problem}" for problem in problems),
        "",
        "If a change was merged but not published yet, run the `upload_reference_stores` DAG in "
        "spatialdata-integration-testing. If a published zip or `requirements.txt` differs, find out which "
        "copy is wrong before replacing anything: published stores are meant never to change.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Compare the mirror with the committed folder; return the exit code."""
    parser = argparse.ArgumentParser(description="Compare the published reference stores with the committed ones.")
    parser.add_argument("--url", default=generate.PUBLIC_URL, help="base URL of the mirror")
    parser.add_argument("--report", type=Path, help="also write the Markdown report to this file")
    parser.add_argument(
        "--published-unchanged",
        action="store_true",
        help="only check that published zips and requirements.txt files are committed unchanged",
    )
    args = parser.parse_args(argv)
    if args.published_unchanged:
        problems = compare_published(args.url)
        text = (
            "Published zips and `requirements.txt` files must not change; add a store under a new name instead:\n\n"
            + "".join(f"- {problem}\n" for problem in problems)
            if problems
            else f"Every published zip and `requirements.txt` at {args.url} is committed unchanged.\n"
        )
    else:
        problems = compare(args.url)
        text = report(args.url, problems)
    sys.stdout.write(text)
    if args.report is not None:
        args.report.write_text(text, encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
