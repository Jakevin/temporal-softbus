#!/usr/bin/env python3
"""Gate 1 Exp 2a + 1b: Conspiracy/Recency Solver on TWO Public-Domain Mystery Novels.

1. Agatha Christie, *The Mysterious Affair at Styles* (PG #863, 13 chapters) — cached cartridges!
   Ground-truth culprits: Alfred Inglethorp + Evelyn Howard (k=2 conspiracy)
2. Arthur Conan Doyle, *The Hound of the Baskervilles* (PG #2852, 15 chapters)
   Ground-truth culprit: Jack Stapleton (k=1 single culprit)
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mlx_lm import load as lm_load

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import QWEN17B, compute_null_ab_shifts, get_single_token_id
from repro.v2_novel_styles_gate0 import (
    CAST_ALIASES as STYLES_CAST,
    CART_DIR as STYLES_CART_DIR,
    RESULTS_DIR,
    SUSPECTS as STYLES_SUSPECTS,
    chunk_chapter_scenes,
    extract_chapter_cartridge,
)
import repro.v2_novel_styles_gate0 as styles_mod
from softbus.temporal import (
    ChapterCartridge,
    CharacterEdge,
    SuspectSceneClaim,
    solve_conspiracy_whodunit,
)

DATA_DIR = REPO_ROOT / "data" / "v2"
HOUND_PATH = DATA_DIR / "pg2852_hound.txt"
HOUND_CART_DIR = RESULTS_DIR / "hound_cartridges"

HOUND_CAST: Dict[str, List[str]] = {
    "Sherlock Holmes": [r"\bSherlock\s+Holmes\b", r"\bHolmes\b"],
    "Dr. Watson": [r"\bDr\.?\s+Watson\b", r"\bWatson\b"],
    "Sir Henry Baskerville": [r"\bSir\s+Henry\b", r"\bHenry\s+Baskerville\b"],
    "Jack Stapleton": [r"\bJack\s+Stapleton\b", r"\bMr\.?\s+Stapleton\b", r"\bStapleton\b"],
    "Beryl Stapleton": [r"\bMiss\s+Stapleton\b", r"\bBeryl\s+Stapleton\b", r"\bBeryl\b"],
    "John Barrymore": [r"\bJohn\s+Barrymore\b", r"\bBarrymore\b"],
    "Mrs. Barrymore": [r"\bMrs\.?\s+Barrymore\b"],
    "Dr. James Mortimer": [r"\bDr\.?\s+Mortimer\b", r"\bMortimer\b"],
    "Laura Lyons": [r"\bLaura\s+Lyons\b", r"\bMrs\.?\s+Lyons\b"],
    "Mr. Frankland": [r"\bMr\.?\s+Frankland\b", r"\bFrankland\b"],
    "Selden": [r"\bSelden\b"],
}

HOUND_SUSPECTS = [
    "Jack Stapleton",
    "John Barrymore",
    "Selden",
    "Dr. James Mortimer",
    "Laura Lyons",
    "Mr. Frankland",
    "Sir Henry Baskerville",
]


def parse_hound_chapters(raw_text: str) -> List[Tuple[int, str, str]]:
    end_marker = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG", raw_text, flags=re.I)
    text = raw_text[: end_marker.start()] if end_marker else raw_text
    matches = list(re.finditer(r"^\s*Chapter\s+(\d+)\.[^\n]*$", text, flags=re.M | re.I))
    assert len(matches) == 15, f"Expected 15 chapters in PG #2852, found {len(matches)}"
    out = []
    for i, m in enumerate(matches):
        ci = int(m.group(1))
        title = m.group(0).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        out.append((ci, title, body))
    return out


def run_trajectory(
    name: str,
    carts: List[ChapterCartridge],
    suspects: List[str],
    gt_culprits: List[str],
    reveal_ch: int,
    **solver_kwargs: Any,
) -> Dict[str, Any]:
    cum_claims: List[SuspectSceneClaim] = []
    cum_edges: List[CharacterEdge] = []
    traj = []
    print(f"\n=== Conspiracy/Recency Trajectory: {name} (GT={gt_culprits}) ===")
    for cart in carts:
        cum_claims.extend(cart.suspect_claims)
        cum_edges.extend(cart.edges)
        res = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges, **solver_kwargs)
        s_rank = [r["suspect"] for r in res["single_ranking"]]
        p_rank = [tuple(r["pair"]) for r in res["pair_ranking"]]
        gt1 = gt_culprits[0]
        gt1_r = s_rank.index(gt1) + 1
        gt_pair_r = None
        if len(gt_culprits) == 2:
            target = tuple(sorted(gt_culprits))
            for idx, pr in enumerate(p_rank, start=1):
                if tuple(sorted(pr)) == target:
                    gt_pair_r = idx
                    break
        phase = "post_reveal" if cart.chapter_idx >= reveal_ch else "spoiler_free"
        row = {
            "chapter": cart.chapter_idx,
            "phase": phase,
            "best_hyp": res["best_hypothesis"],
            "single_top1": s_rank[0],
            "single_top3": s_rank[:3],
            "gt_primary_rank": gt1_r,
            "gt_pair_top10_rank": gt_pair_r,
            "pair_top1": list(p_rank[0]),
            "pair_top3": [list(p) for p in p_rank[:3]],
            "lie_rates": res["lie_rates_as_guilty"],
            "cum_claims": len(cum_claims),
            "cum_edges": len(cum_edges),
        }
        traj.append(row)
        pr_str = f"pair#{gt_pair_r}" if gt_pair_r is not None else "pair>10"
        print(
            f"  Ch.{cart.chapter_idx:02d} [{phase:12s}] | k={res['best_hypothesis']['k']} "
            f"best={res['best_hypothesis']['culprits']} | "
            f"top1={s_rank[0]:21s} | {gt1.split()[0]}=#{gt1_r} "
            f"{pr_str if len(gt_culprits)==2 else ''} | topPair={list(p_rank[0])}"
        )
    return {"novel": name, "ground_truth": gt_culprits, "n_chapters": len(carts), "trajectory": traj}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--styles-only", action="store_true")
    args = ap.parse_args()

    # Load cached Styles cartridges
    styles_carts = [
        ChapterCartridge.from_dict(json.loads((STYLES_CART_DIR / f"ch_{ci:02d}.json").read_text(encoding="utf-8")))
        for ci in range(1, 14)
    ]
    styles_res = run_trajectory(
        "The Mysterious Affair at Styles (PG #863)",
        styles_carts,
        STYLES_SUSPECTS,
        ["Alfred Inglethorp", "Evelyn Howard"],
        reveal_ch=13,
    )

    if args.styles_only:
        return

    # Compile Hound of the Baskervilles (PG #2852) strictly causally
    HOUND_CART_DIR.mkdir(parents=True, exist_ok=True)
    raw = HOUND_PATH.read_text(encoding="utf-8", errors="replace")
    chapters = parse_hound_chapters(raw)
    missing = [ch for ch in chapters if not (HOUND_CART_DIR / f"ch_{ch[0]:02d}.json").exists()]
    if missing:
        print(f"\n=== Compiling {len(missing)} chapters of PG #2852 (*Hound of the Baskervilles*) ===", flush=True)
        # Temporarily redirect module globals used by extract_chapter_cartridge
        orig_cast, orig_sus = styles_mod.CAST_ALIASES, styles_mod.SUSPECTS
        styles_mod.CAST_ALIASES = HOUND_CAST
        styles_mod.SUSPECTS = HOUND_SUSPECTS
        try:
            model, tok = lm_load(QWEN17B)
            cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "Yes", "No"]}
            ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
            for ci, title, body in missing:
                t0 = time.perf_counter()
                cart = extract_chapter_cartridge(model, tok, cand_map, ab_shifts, ci, title, body)
                out_p = HOUND_CART_DIR / f"ch_{ci:02d}.json"
                out_p.write_text(json.dumps(cart.to_dict(), indent=2), encoding="utf-8")
                print(
                    f"  [Hound Ch.{ci:02d}] scenes={len(cart.scenes)} claims={len(cart.suspect_claims)} "
                    f"edges={len(cart.edges)} size={out_p.stat().st_size/1024:.1f}KB ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
            del model, tok
            gc.collect()
        finally:
            styles_mod.CAST_ALIASES = orig_cast
            styles_mod.SUSPECTS = orig_sus

    hound_carts = [
        ChapterCartridge.from_dict(json.loads((HOUND_CART_DIR / f"ch_{ci:02d}.json").read_text(encoding="utf-8")))
        for ci in range(1, 16)
    ]
    hound_res = run_trajectory(
        "The Hound of the Baskervilles (PG #2852)",
        hound_carts,
        HOUND_SUSPECTS,
        ["Jack Stapleton"],
        reveal_ch=14,
    )

    out_p = RESULTS_DIR / "gate1_novels_summary.json"
    out_p.write_text(json.dumps({"styles": styles_res, "hound": hound_res}, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved combined novels report -> {out_p}")


if __name__ == "__main__":
    main()
