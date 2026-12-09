"""Record Breakwater's adoption signals once a day, appending to a CSV.

    GITHUB_TOKEN=... python scripts/adoption_metrics.py metrics/adoption.csv [--repo OWNER/NAME]

Breakwater has no telemetry and this script adds none. It reads public or owner-visible counters:

- PyPI downloads (pypistats.org, mirrors excluded): last day, week and month.
- GitHub traffic (owner token needed): views and unique visitors, clones and unique cloners over 14 days,
  and the top referrers.
- GitHub community: stars, forks, watchers, and issues and pull requests opened by anyone but the owner.

Downloads and clones count machines and CI, not people. The number that matters is the hand-kept list of
active users (see the "Active users" section of docs/RELEASING.md); these counters only show whether outreach
is reaching anyone. GitHub keeps traffic for 14 days only, so run this daily (cron, or a scheduled workflow).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

PACKAGE = "breakwater-qec"


def get(url: str, token: str | None = None):
    req = urllib.request.Request(
        url, headers={"User-Agent": "breakwater-adoption-metrics", "Accept": "application/vnd.github+json"}
    )
    if token and "api.github.com" in url:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"_error": e.code}
    except urllib.error.URLError as e:
        return {"_error": str(e.reason)}


def pypi() -> dict:
    d = get(f"https://pypistats.org/api/packages/{PACKAGE}/recent")
    data = d.get("data", {}) if isinstance(d, dict) else {}
    return {
        "pypi_last_day": data.get("last_day"),
        "pypi_last_week": data.get("last_week"),
        "pypi_last_month": data.get("last_month"),
    }


def github(repo: str, token: str | None) -> dict:
    api = f"https://api.github.com/repos/{repo}"
    info = get(api, token)
    owner = repo.split("/")[0].lower()
    out = {
        "stars": info.get("stargazers_count"),
        "forks": info.get("forks_count"),
        "watchers": info.get("subscribers_count"),
    }
    views = get(f"{api}/traffic/views", token)
    clones = get(f"{api}/traffic/clones", token)
    out.update(
        {
            "views_14d": views.get("count"),
            "unique_visitors_14d": views.get("uniques"),
            "clones_14d": clones.get("count"),
            "unique_cloners_14d": clones.get("uniques"),
        }
    )
    refs = get(f"{api}/traffic/popular/referrers", token)
    out["top_referrers"] = (
        ";".join(f"{r['referrer']}:{r['uniques']}" for r in refs) if isinstance(refs, list) else ""
    )
    outside, page = set(), 1
    while True:
        items = get(f"{api}/issues?state=all&per_page=100&page={page}", token)
        if not isinstance(items, list) or not items:
            break
        outside.update(
            i["user"]["login"]
            for i in items
            if i["user"]["login"].lower() != owner and not i["user"]["login"].endswith("[bot]")
        )
        page += 1
    out["outside_issue_or_pr_authors"] = len(outside)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--repo", default="Noro-Official/breakwater")
    args = ap.parse_args()
    row = {"date": dt.date.today().isoformat(), **pypi(), **github(args.repo, os.environ.get("GITHUB_TOKEN"))}
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    new = not args.csv.exists()
    with args.csv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
