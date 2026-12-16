"""Download the files this analysis needs straight from the SkillCorner open-data GitHub repository.

Tracking files are stored with Git LFS, so they are fetched from GitHub's media host. The repository commit is pinned,
so a later change in the source data cannot silently change the results.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path

REPO = "SkillCorner/opendata"
COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data"
LFS = f"https://media.githubusercontent.com/media/{REPO}/{COMMIT}/data"

# file suffix -> base URL (the *.jsonl tracking files are LFS objects)
FILES = {"match.json": RAW, "dynamic_events.csv": RAW, "tracking_extrapolated.jsonl": LFS}


def _fetch(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``; the file appears only after a complete, non-pointer download."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    with open(part, "rb") as fh:
        if fh.read(40).startswith(b"version https://git-lfs"):
            part.unlink()
            raise RuntimeError(f"{url} returned a Git LFS pointer instead of the file")
    os.replace(part, dest)


def ensure_data(target: Path | str, verbose: bool = True) -> Path:
    """Return a data folder usable by ``acup.data`` and set ``SKILLCORNER_DATA_DIR``.

    An already configured ``SKILLCORNER_DATA_DIR`` (a local clone) is used as it is. Otherwise the files of all matches
    listed in ``matches.json`` are downloaded into ``target`` (about 1.8 GB, only once).
    """
    configured = os.environ.get("SKILLCORNER_DATA_DIR")
    if configured and (Path(configured) / "matches.json").exists():
        return Path(configured)
    target = Path(target).resolve()
    if not (target / "matches.json").exists():
        _fetch(f"{RAW}/matches.json", target / "matches.json")
    ids = [m["id"] for m in json.loads((target / "matches.json").read_text(encoding="utf-8"))]
    for i, match_id in enumerate(ids, 1):
        for suffix, base in FILES.items():
            name = f"{match_id}_{suffix}"
            dest = target / "matches" / str(match_id) / name
            if not dest.exists():
                _fetch(f"{base}/matches/{match_id}/{name}", dest)
        if verbose:
            print(f"match {i}/{len(ids)} ready ({match_id})", flush=True)
    os.environ["SKILLCORNER_DATA_DIR"] = str(target)
    return target
