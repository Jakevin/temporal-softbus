#!/usr/bin/env python3
"""Fetch TAUR-Lab/MuSR CSVs and Project Gutenberg #863 for Gate 0."""

from __future__ import annotations

import ast
import csv
import re
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "v2"
MUSR_DIR = DATA_DIR / "musr"
NOVEL_PATH = DATA_DIR / "pg863_styles.txt"
NOVEL_URL = "https://www.gutenberg.org/cache/epub/863/pg863.txt"


def verify_musr_csv(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for i, row in enumerate(rows):
        choices = ast.literal_eval(row["choices"])
        ans_idx = int(row["answer_index"])
        assert isinstance(choices, list) and len(choices) >= 2, f"{path.name} row {i} bad choices"
        assert 0 <= ans_idx < len(choices), f"{path.name} row {i} ans_idx out of range"
        assert row["narrative"].strip(), f"{path.name} row {i} empty narrative"
        assert row["question"].strip(), f"{path.name} row {i} empty question"
    print(f"[OK] {path.name}: {len(rows)} rows verified (keys={list(rows[0].keys())})")
    print(f"     sample question: {rows[0]['question']}")
    print(f"     sample choices : {ast.literal_eval(rows[0]['choices'])} -> ans={rows[0]['answer_index']}")
    return len(rows)


def main() -> None:
    MUSR_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("murder_mystery.csv", "object_placements.csv"):
        dst = Path(
            hf_hub_download(
                repo_id="TAUR-Lab/MuSR",
                filename=fname,
                repo_type="dataset",
                local_dir=str(MUSR_DIR),
            )
        )
        verify_musr_csv(dst)

    if not NOVEL_PATH.exists() or NOVEL_PATH.stat().st_size < 100_000:
        print(f"Downloading {NOVEL_URL} -> {NOVEL_PATH}")
        req = urllib.request.Request(NOVEL_URL, headers={"User-Agent": "SoftBus-v2-Research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            NOVEL_PATH.write_bytes(resp.read())

    text = NOVEL_PATH.read_text(encoding="utf-8", errors="replace")
    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]
    found = []
    for r in romans:
        pat = re.compile(rf"^\s*CHAPTER\s+{r}\b", re.MULTILINE)
        matches = pat.findall(text)
        if matches:
            found.append(r)
    print(f"[OK] {NOVEL_PATH.name}: {len(text):,} chars, {len(found)}/13 chapters found: {found}")
    assert len(found) == 13, f"Expected 13 chapters, found {found}"


if __name__ == "__main__":
    main()
