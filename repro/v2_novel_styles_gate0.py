#!/usr/bin/env python3
"""Gate 0 Full-Novel End-to-End Test: Agatha Christie's 'The Mysterious Affair at Styles' (PG #863).

Strictly causal chapter-by-chapter cartridge compilation (Ch. 1..13):
  - Ch. 1..12: Spoiler-free investigation phase (never reads Ch. > t)
  - Ch. 13   : Post-reveal check
Extracts:
  1. Evolving Character Relationship Graph (binary Yes/No interaction gate -> 5-way relation)
  2. Suspect Means/Motive/Opportunity + speaker_is_self Soft-IR (same calibrated A/B/C probes as MuSR)
Runs incremental hot-swap solver solve_unreliable_narrator_whodunit on cumulative cartridges C_1..C_t.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from mlx_lm import load as lm_load

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    MM_ATTR_SPECS,
    QWEN17B,
    _make_mm_abc_prompt,
    _softmax_np,
    compute_null_ab_shifts,
    format_chat_prompt,
    get_single_token_id,
    next_token_logits,
    next_token_probs,
    yes_no_prob,
)
from softbus.temporal import (
    ChapterCartridge,
    CharacterEdge,
    SuspectSceneClaim,
    solve_unreliable_narrator_whodunit,
)

DATA_DIR = REPO_ROOT / "data" / "v2"
NOVEL_PATH = DATA_DIR / "pg863_styles.txt"
RESULTS_DIR = REPO_ROOT / "results" / "v2"
CART_DIR = RESULTS_DIR / "styles_cartridges"

ROMANS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]

# Canonical cast of 10 characters and alias patterns
CAST_ALIASES: Dict[str, List[str]] = {
    "Emily Inglethorp": [r"\bEmily\s+Inglethorp\b", r"\bMrs\.?\s+Inglethorp\b", r"\bMrs\.?\s+Cavendish\b"],
    "Alfred Inglethorp": [r"\bAlfred\s+Inglethorp\b", r"\bMr\.?\s+Inglethorp\b", r"\bAlfred\b"],
    "John Cavendish": [r"\bJohn\s+Cavendish\b", r"\bJohn\b"],
    "Mary Cavendish": [r"\bMary\s+Cavendish\b", r"\bMary\b"],
    "Lawrence Cavendish": [r"\bLawrence\s+Cavendish\b", r"\bLawrence\b"],
    "Evelyn Howard": [r"\bEvelyn\s+Howard\b", r"\bMiss\s+Howard\b", r"\bEvelyn\b"],
    "Cynthia Murdoch": [r"\bCynthia\s+Murdoch\b", r"\bCynthia\b"],
    "Dr. Bauerstein": [r"\bDr\.?\s+Bauerstein\b", r"\bBauerstein\b"],
    "Hercule Poirot": [r"\bHercule\s+Poirot\b", r"\bPoirot\b"],
    "Arthur Hastings": [r"\bArthur\s+Hastings\b", r"\bHastings\b"],
}

# 7 primary murder suspects (excludes victim Emily Inglethorp & detectives Poirot/Hastings)
SUSPECTS = [
    "Alfred Inglethorp",
    "John Cavendish",
    "Mary Cavendish",
    "Lawrence Cavendish",
    "Evelyn Howard",
    "Cynthia Murdoch",
    "Dr. Bauerstein",
]

GROUND_TRUTH_CULPRITS = ["Alfred Inglethorp", "Evelyn Howard"]

REL_LABELS = {
    "A": "family_or_ally",
    "B": "conflict_or_hostile",
    "C": "financial_or_inheritance_motive",
    "D": "secret_or_suspicious",
    "E": "alibi_or_witness",
}


def parse_chapters(raw_text: str) -> List[Tuple[int, str, str]]:
    """Extract Chapters I..XIII cleanly, stripping Project Gutenberg header & footer."""
    # Drop Gutenberg footer first
    end_marker = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG", raw_text, flags=re.I)
    text = raw_text[: end_marker.start()] if end_marker else raw_text

    # Find chapter headings AFTER the Table of Contents (use the LAST occurrence of CHAPTER I..XIII)
    # Better: find the second occurrence of CHAPTER I. (TOC appears first, body appears second).
    positions: List[Tuple[int, int, str]] = []
    for ci, r in enumerate(ROMANS, start=1):
        pat = re.compile(rf"^\s*CHAPTER\s+{r}\.[^\n]*$", re.MULTILINE)
        matches = list(pat.finditer(text))
        if not matches:
            raise ValueError(f"Missing CHAPTER {r}")
        # Choose last match that precedes the next chapter / has substantial text
        m = matches[-1]
        positions.append((ci, m.start(), m.group(0).strip()))

    positions.sort(key=lambda x: x[1])
    chapters: List[Tuple[int, str, str]] = []
    for i, (ci, start, title) in enumerate(positions):
        end = positions[i + 1][1] if i + 1 < len(positions) else len(text)
        body = text[start + len(title) : end].strip()
        chapters.append((ci, title, body))
    return chapters


def chunk_chapter_scenes(body: str, target_words: int = 400) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    scenes: List[str] = []
    buf: List[str] = []
    w_cnt = 0
    for p in paras:
        pw = len(p.split())
        if buf and w_cnt + pw > target_words:
            scenes.append("\n\n".join(buf))
            buf = [p]
            w_cnt = pw
        else:
            buf.append(p)
            w_cnt += pw
    if buf:
        scenes.append("\n\n".join(buf))
    return scenes


def detect_characters(text: str) -> List[str]:
    present: List[str] = []
    for name, pats in CAST_ALIASES.items():
        if any(re.search(pat, text) for pat in pats):
            present.append(name)
    return present


def extract_chapter_cartridge(
    model: Any,
    tok: Any,
    cand_map: Dict[str, int],
    ab_shifts: Dict[str, float],
    ch_idx: int,
    title: str,
    body: str,
    max_pairs_per_scene: int = 6,
) -> ChapterCartridge:
    scenes = chunk_chapter_scenes(body, target_words=400)
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    rel_letters = ["A", "B", "C", "D", "E"]
    rel_ids = [cand_map[l] for l in rel_letters]

    sys_yn = "You are a careful literary detective assistant. Answer with ONLY Yes or No."
    sys_abc = "You are a careful detective evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    sys_rel = "You are a careful literary relationship classifier. Output ONLY ONE single capital letter (A, B, C, D, or E)."

    # Track best edge per undirected pair within this chapter
    best_edges: Dict[Tuple[str, str], CharacterEdge] = {}
    claims: List[SuspectSceneClaim] = []

    for si, sc in enumerate(scenes):
        present = detect_characters(sc)

        # 1) Suspect MMO + speaker_is_self Soft-IR (same calibrated probes as MuSR)
        for sus in present:
            if sus not in SUSPECTS:
                continue
            u_self = (
                f"Passage (Agatha Christie, Ch. {ch_idx}):\n{sc}\n\n"
                f"Question: Is the evidence about {sus} in this passage mainly {sus}'s own spoken claim, "
                f"excuse, or denial (Yes), rather than objective facts, forensics, the detective's observation, "
                f"or third-party witnesses (No)?\nAnswer Yes or No:"
            )
            speaker_is_self = yes_no_prob(model, tok, format_chat_prompt(tok, u_self, sys_yn), yn_ids)

            triples: Dict[str, Tuple[float, float, float]] = {}
            for key, attr_desc, attr_short in MM_ATTR_SPECS:
                u = _make_mm_abc_prompt(sc, sus, attr_desc, attr_short)
                lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_abc), ["A", "B", "C"], abc_ids)
                sh = float(ab_shifts.get(key, 0.0))
                probs = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
                triples[key] = (float(probs[1]), float(probs[0]), float(probs[2]))

            claims.append(
                SuspectSceneClaim(
                    scene_idx=ch_idx * 100 + si,
                    suspect=sus,
                    speaker_is_self=speaker_is_self,
                    p_means=triples["means"],
                    p_motive=triples["motive"],
                    p_opp=triples["opp"],
                    quote=re.sub(r"\s+", " ", sc)[:240],
                )
            )

        # 2) Binary-gated Character Relationship Graph edges
        pairs: List[Tuple[str, str]] = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                pairs.append((present[i], present[j]))
        # Prioritize pairs involving suspects / victim over pure Poirot-Hastings chatter
        pairs.sort(key=lambda pr: (0 if (pr[0] in SUSPECTS or pr[1] in SUSPECTS) else 1))
        for a, b in pairs[:max_pairs_per_scene]:
            u_gate = (
                f"Passage:\n{sc[:1600]}\n\n"
                f"Question: Does this passage show a meaningful interaction, conflict, secret, financial tie, "
                f"or alibi/witness link between {a} and {b} (not just mentioning both names in passing)?\n"
                f"Answer Yes or No:"
            )
            p_int = yes_no_prob(model, tok, format_chat_prompt(tok, u_gate, sys_yn), yn_ids)
            if p_int < 0.55:
                continue

            u_rel = (
                f"Passage:\n{sc[:1600]}\n\n"
                f"Question: What is the primary relationship or event between {a} and {b} in this passage?\n"
                f"A) family_or_ally (warm, supportive, collaborating, close family)\n"
                f"B) conflict_or_hostile (quarrel, dislike, distrust, accusation, tension)\n"
                f"C) financial_or_inheritance_motive (will, money, debt, estate, inheritance)\n"
                f"D) secret_or_suspicious (concealing info, secret meeting, suspicious behavior)\n"
                f"E) alibi_or_witness (testimony, seeing whereabouts, verifying timing)\n"
                f"Output ONLY the single capital letter (A, B, C, D, or E):"
            )
            rp = next_token_probs(model, tok, format_chat_prompt(tok, u_rel, sys_rel), rel_letters, rel_ids)
            best_l = max(rel_letters, key=lambda l: rp[l])
            conf = float(p_int * rp[best_l])
            key = (min(a, b), max(a, b))
            prev = best_edges.get(key)
            if prev is None or conf > prev.confidence:
                best_edges[key] = CharacterEdge(
                    chapter_idx=ch_idx,
                    src=key[0],
                    dst=key[1],
                    relation=REL_LABELS[best_l],
                    confidence=round(conf, 4),
                    quote=re.sub(r"\s+", " ", sc)[:220],
                )

    return ChapterCartridge(
        chapter_idx=ch_idx,
        title=title,
        scenes=[f"[Ch.{ch_idx} S{i}] {len(s.split())}w" for i, s in enumerate(scenes)],
        edges=sorted(best_edges.values(), key=lambda e: -e.confidence),
        suspect_claims=claims,
    )


def main() -> None:
    CART_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_text = NOVEL_PATH.read_text(encoding="utf-8", errors="replace")
    chapters = parse_chapters(raw_text)
    print(f"[OK] Parsed {len(chapters)} chapters from PG #863 (*The Mysterious Affair at Styles*)", flush=True)
    for ci, title, body in chapters:
        print(f"  Ch.{ci:02d}: {title:42s} ({len(body.split()):5d} words)", flush=True)

    # Compile any missing chapter cartridges strictly causally
    missing = [ch for ch in chapters if not (CART_DIR / f"ch_{ch[0]:02d}.json").exists()]
    ab_shifts: Dict[str, float] = {}
    if missing:
        print(f"\n=== Loading Qwen3-1.7B to compile {len(missing)} chapters ===", flush=True)
        model, tok = lm_load(QWEN17B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "Yes", "No"]}
        ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
        print("Null-passage A/B shifts:", {k: round(v, 4) for k, v in ab_shifts.items()}, flush=True)

        for ci, title, body in missing:
            t0 = time.perf_counter()
            cart = extract_chapter_cartridge(model, tok, cand_map, ab_shifts, ci, title, body)
            out_p = CART_DIR / f"ch_{ci:02d}.json"
            out_p.write_text(json.dumps(cart.to_dict(), indent=2), encoding="utf-8")
            print(
                f"  [Compiled Ch.{ci:02d}] scenes={len(cart.scenes)} claims={len(cart.suspect_claims)} "
                f"edges={len(cart.edges)} size={out_p.stat().st_size/1024:.1f}KB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        del model, tok
        gc.collect()

    # Load all 13 cartridges and run spoiler-free chapter-by-chapter hot-swap
    all_carts = [
        ChapterCartridge.from_dict(json.loads((CART_DIR / f"ch_{ci:02d}.json").read_text(encoding="utf-8")))
        for ci, _, _ in chapters
    ]
    total_bytes = sum((CART_DIR / f"ch_{ci:02d}.json").stat().st_size for ci, _, _ in chapters)

    cum_claims: List[SuspectSceneClaim] = []
    cum_edges: List[CharacterEdge] = []
    trajectory: List[Dict[str, Any]] = []

    print("\n=== Chapter-by-Chapter Hot-Swap Suspect Trajectory ===")
    for cart in all_carts:
        cum_claims.extend(cart.suspect_claims)
        cum_edges.extend(cart.edges)
        pred_idx, energies, diag = solve_unreliable_narrator_whodunit(
            SUSPECTS,
            cum_claims,
            lam_lie_guilty=0.6,
            lam_lie_innocent=1.8,
            lam_uniq=1e6,
            self_discount_weight=1.0,
        )
        ranked = sorted(SUSPECTS, key=lambda s: energies[s])
        ranks = {s: ranked.index(s) + 1 for s in SUSPECTS}
        unique_pairs = {(e.src, e.dst) for e in cum_edges}
        nodes = sorted({e.src for e in cum_edges} | {e.dst for e in cum_edges})
        phase = "post_reveal" if cart.chapter_idx == 13 else "spoiler_free"
        trajectory.append(
            {
                "chapter": cart.chapter_idx,
                "title": cart.title,
                "phase": phase,
                "cum_claims": len(cum_claims),
                "cum_edges": len(cum_edges),
                "unique_char_pairs": len(unique_pairs),
                "graph_nodes": len(nodes),
                "top1": ranked[0],
                "top3": ranked[:3],
                "alfred_rank": ranks["Alfred Inglethorp"],
                "evelyn_rank": ranks["Evelyn Howard"],
                "energies": {s: round(energies[s], 2) for s in ranked},
                "r_as_guilty": diag["r_as_guilty"],
            }
        )
        print(
            f"  Ch.{cart.chapter_idx:02d} [{phase:12s}] | top1={ranked[0]:18s} | "
            f"Alfred=#{ranks['Alfred Inglethorp']} Evelyn=#{ranks['Evelyn Howard']} | "
            f"claims={len(cum_claims):3d} edges={len(cum_edges):3d} pairs={len(unique_pairs):2d}"
        )

    # Top character relationship edges across full novel (by confidence, deduplicated per pair+relation)
    seen_pr = set()
    top_edges_out = []
    for e in sorted(cum_edges, key=lambda x: -x.confidence):
        k = (e.src, e.dst, e.relation)
        if k in seen_pr:
            continue
        seen_pr.add(k)
        top_edges_out.append(e.to_dict())
        if len(top_edges_out) >= 20:
            break

    report = {
        "novel": "The Mysterious Affair at Styles (Agatha Christie, Project Gutenberg #863)",
        "ground_truth_culprits": GROUND_TRUTH_CULPRITS,
        "suspects": SUSPECTS,
        "ab_shifts": {k: round(float(v), 4) for k, v in ab_shifts.items()},
        "n_chapters": len(all_carts),
        "total_cartridge_kb": round(total_bytes / 1024.0, 2),
        "trajectory": trajectory,
        "top_character_edges": top_edges_out,
    }
    out_path = RESULTS_DIR / "gate0_styles_novel.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved full novel report -> {out_path} (total cartridges: {report['total_cartridge_kb']:.1f} KB)")


if __name__ == "__main__":
    main()
