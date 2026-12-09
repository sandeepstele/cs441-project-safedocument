#!/usr/bin/env python3
"""Fetch UK Companies House bulk accounts: real public business prose, free.

Produces `data/raw/companies_house/Accounts_Bulk_Data-<date>.zip` and
`data/manifests/companies_house_fetch.json` (provenance). Reads nothing from
the project. Called from the command line.

Why this source. It is the best-matched public negative corpus found for this
project: inline-XBRL annual accounts as machine-readable XHTML, no API key,
no published rate limit, static URLs. One daily file holds ~18,900 filings
and projects to ~247,000 prose paragraphs.

# why: THE DATA IS PERISHABLE AND THIS SCRIPT CANNOT RECOVER IT. Companies
# House retains each daily and monthly accounts file for SEVEN DAYS. There is
# no archive and no backfill, so a URL older than a week returns nothing and
# re-running this script reproduces NOTHING. That is the opposite of every
# other fetch script here (EDGAR, UCSF and the DOJ exhibit pages are all
# stable), so the zips in data/raw/ are the only copy and the manifest's
# recorded digests are the only proof of what was fetched. Treat them as
# primary data, not as a cache.

# why: a generic User-Agent, not a contact address. The SEC requires an
# identifying email and Sandeep authorised `ss348@illinois.edu` for EDGAR
# specifically. Companies House requires no identification, so none is sent --
# a personal address goes to a third party only where it is actually required.

Licence. Companies House does NOT publish register data under the Open
Government Licence, contrary to the obvious assumption. Its own guidance
instead states: "We impose no rules or requirements on how the information on
the public register is used." That is a disclaimer of conditions rather than
an affirmative grant. Quote that sentence in the report rather than claiming
an OGL licence it does not carry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safedoc.config import MANIFESTS, RAW  # noqa: E402

#: Where the daily files live. Date-stamped, seven-day retention.
BASE = "https://download.companieshouse.gov.uk/Accounts_Bulk_Data-{date}.zip"

#: Sent instead of a contact address -- see the module docstring.
USER_AGENT = "cs441-safedoc-research/1.0"

#: Companies House's retention window, in days. Governs which dates can
#: possibly succeed.
# why: seven days is the published retention, and it is the single most
# important operational fact about this source. A date outside it is not a
# transient failure to retry; the file is gone permanently.
RETENTION_DAYS = 7


def recent_dates(n: int) -> list[str]:
    """The `n` most recent weekday dates, newest first, as YYYY-MM-DD.

    Args:
        n: How many dates to return.

    Returns:
        ISO date strings. Weekends are skipped because Companies House
        publishes on working days only, so a Saturday URL 404s.
    """
    out: list[str] = []
    day = datetime.now(timezone.utc).date()
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day -= timedelta(days=1)
    return out


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks.

    Args:
        path: File to digest.

    Returns:
        64-character hex digest.
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(date: str, out_dir: Path) -> dict | None:
    """Download one daily file. Returns its record, or None on failure.

    Args:
        date: YYYY-MM-DD.
        out_dir: Directory to write into; created if absent.

    Returns:
        ``{"date", "url", "path", "bytes", "sha256"}``, or None if the
        request failed (most often because the date is outside the
        seven-day retention window).
    """
    url = BASE.format(date=date)
    dest = out_dir / f"Accounts_Bulk_Data-{date}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
    except Exception as exc:  # noqa: BLE001
        print(f"  {date}: FAILED ({exc})", file=sys.stderr)
        dest.unlink(missing_ok=True)
        return None
    size = dest.stat().st_size
    print(f"  {date}: {size:,} bytes")
    return {"date": date, "url": url, "path": str(dest.relative_to(ROOT)),
            "bytes": size, "sha256": sha256(dest)}


def git_provenance() -> dict:
    """Commit and dirty flag for the manifest.

    Returns:
        ``{"git_commit": str, "git_dirty": bool | None}``; commit is
        ``"unknown"`` and the flag None when git is unavailable.
    """
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
    except Exception:  # noqa: BLE001
        rev, dirty = "unknown", None
    return {"git_commit": rev, "git_dirty": dirty}


def main() -> int:
    """Fetch the requested dates and write provenance. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=3,
                        help=f"how many recent weekdays to fetch (retention is "
                             f"{RETENTION_DAYS} days; more will fail)")
    parser.add_argument("--dates", nargs="*", default=None,
                        help="explicit YYYY-MM-DD dates instead of recent ones")
    args = parser.parse_args()

    dates = args.dates or recent_dates(args.days)
    out_dir = RAW / "companies_house"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"fetching {len(dates)} daily file(s) into {out_dir.relative_to(ROOT)}")
    records = [r for d in dates if (r := fetch(d, out_dir)) is not None]

    if not records:
        print("nothing fetched -- every date is likely outside the seven-day "
              "retention window, in which case the data is gone permanently",
              file=sys.stderr)
        return 1

    manifest = {
        **git_provenance(),
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "UK Companies House bulk accounts (inline XBRL)",
        "licence_note": ("Not OGL. Companies House states: 'We impose no rules "
                         "or requirements on how the information on the public "
                         "register is used.' A disclaimer of conditions, not a "
                         "grant."),
        "retention_days": RETENTION_DAYS,
        "reproducible": False,
        "reproducibility_note": ("Seven-day retention with no archive. Re-running "
                                 "this script after the window reproduces nothing; "
                                 "the files in data/raw/ are the only copy."),
        "user_agent": USER_AGENT,
        "files": records,
        "total_bytes": sum(r["bytes"] for r in records),
        "script": "scripts/68_fetch_companies_house.py",
    }
    out = MANIFESTS / "companies_house_fetch.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n{len(records)} file(s), {manifest['total_bytes']:,} bytes")
    print(f"provenance -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
