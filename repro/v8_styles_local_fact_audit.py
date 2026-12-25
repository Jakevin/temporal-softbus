#!/usr/bin/env python3
"""Gate 8: Pretraining Memorization & Strict Local-Fact Prompt Audit on 'Styles' (13 ch., 56K words).

Uses frozen Qwen3-1.7B with zero oracle coreference and zero rolling context:
  1. Verifies exact Ch. 1..13 baseline reproduction on cached Original (MRR2=0.929)
     and Anonymized (MRR2=0.159) Styles cartridges (with edges, identical to Table 6).
  2. Computes zero-story per-suspect Name-Only Soft-IR priors (excess_over_alex)
     and applies exact softmax-inverted Name-Prior Subtraction to both cached series.
  3. Runs a full 13-chapter causal extraction on 100% entity-anonymized 'Styles'
     (0 residual original-name leaks) under a STRICT LOCAL-FACT PROMPT that explicitly
     prohibits global mystery speculation, accelerated via exact shared-prefix KV-caching.
  4. Evaluates both (a) Anon + Local-Fact and (b) Anon + Local-Fact + Name-Prior Centering.

Output: `data/results/gate8_styles_local_fact_audit.json`.
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load as lm_load

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_musr_gate0 import (
    MM_ATTR_SPECS,
    QWEN17B,
    _make_mm_abc_prompt,
    _softmax_np,
    format_chat_prompt,
    get_single_token_id,
    next_token_logits,
)
from repro.v2_novel_styles_gate0 import SUSPECTS as ORIG_SUSPECTS, chunk_chapter_scenes, parse_chapters
from repro.v5_anonymized_novel_and_tomi_traces import (
    ANON_CAST,
    ANON_GT,
    ANON_SUSPECTS,
    FORBIDDEN_ORIGINALS,
    anonymize_text,
)
from repro.v6_prefix_kv_and_clean_novels import (
    prefill_prefix,
    score_full_unshared,
    score_suffix_cached,
    split_common_prefix,
)
from temporal_softbus import (
    CharacterEdge,
    SuspectSceneClaim,
    hard_sat_whodunit,
    solve_conspiracy_whodunit,
)

DATA_DIR = Path(os.environ.get("TEMPORAL_SOFTBUS_DATA_DIR", str(TSB_ROOT / "data")))
DEFAULT_RES_V2 = DATA_DIR.parent.parent / "results" / "v2"
CART_ROOT = Path(os.environ.get("TEMPORAL_SOFTBUS_CARTRIDGE_DIR", str(DEFAULT_RES_V2)))
NOVEL_PATH = DATA_DIR / "pg863_styles.txt"
OUT_JSON = TSB_ROOT / "data" / "results" / "gate8_styles_local_fact_audit.json"

ORIG_GT = "Alfred Inglethorp"
NULL_PASSAGE = "The detective sipped coffee and looked out the window at the quiet street."

SYS_GLOBAL = "You are a careful detective evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
SYS_LOCAL = (
    "You are a strict literal-fact extractor. Judge ONLY explicit statements inside the given excerpt. "
    "Never speculate about the overall mystery or character reputations. "
    "Output ONLY ONE single capital letter (A, B, or C)."
)
SYS_SELF = "You are a careful literary detective assistant. Answer with ONLY Yes or No."


def _make_local_fact_suffix(suspect: str, attr_desc: str, attr_short: str) -> str:
    return (
        f"Question: Strictly based ONLY on explicit literal facts directly stated in this excerpt "
        f"(no global guessing about the overall case), does this excerpt state that {suspect} had {attr_desc}?\n"
        f"A) YES -- this excerpt explicitly states a concrete literal fact giving {suspect} {attr_short}\n"
        f"B) NO -- this excerpt explicitly states a literal fact ruling out {suspect} on {attr_short} "
        f"(alibi, absence, inability, or explicit lack)\n"
        f"C) NEITHER -- this excerpt does not explicitly establish either way\n"
        f"Output ONLY the single capital letter (A, B, or C):"
    )


def _detect_anon(text: str) -> List[str]:
    return [name for name, pats in ANON_CAST.items() if any(re.search(p, text) for p in pats)]


def _shift_triple(p: Tuple[float, float, float], excess_delta_ab: float) -> Tuple[float, float, float]:
    """Exact softmax inversion on (p_F, p_T, p_U): note p_F=B (idx 0), p_T=A (idx 1), p_U=C (idx 2)."""
    arr = np.clip(np.array(p, dtype=np.float64), 1e-12, 1.0)
    lg = np.log(arr)
    # Subtract excess_delta_ab (= 0.5*(lg_A - lg_B)) from A (idx 1), add to B (idx 0)
    lg[1] -= excess_delta_ab
    lg[0] += excess_delta_ab
    lg -= lg.max()
    ex = np.exp(lg)
    ex /= ex.sum()
    return (float(ex[0]), float(ex[1]), float(ex[2]))


def _compute_shifts(
    model: Any,
    tok: Any,
    abc_ids: List[int],
    suspects: List[str],
    *,
    local_fact: bool,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    sys_msg = SYS_LOCAL if local_fact else SYS_GLOBAL
    base_shifts: Dict[str, float] = {}
    for key, desc, short in MM_ATTR_SPECS:
        u = (
            f"Passage:\n{NULL_PASSAGE}\n\n" + _make_local_fact_suffix("Alex", desc, short)
            if local_fact
            else _make_mm_abc_prompt(NULL_PASSAGE, "Alex", desc, short)
        )
        lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_msg), ["A", "B", "C"], abc_ids)
        base_shifts[key] = float(0.5 * (lg[0] - lg[1]))

    excess: Dict[str, Dict[str, float]] = {}
    for s in suspects:
        d: Dict[str, float] = {}
        for key, desc, short in MM_ATTR_SPECS:
            u = (
                f"Passage:\n{NULL_PASSAGE}\n\n" + _make_local_fact_suffix(s, desc, short)
                if local_fact
                else _make_mm_abc_prompt(NULL_PASSAGE, s, desc, short)
            )
            lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_msg), ["A", "B", "C"], abc_ids)
            raw = float(0.5 * (lg[0] - lg[1]))
            d[key] = round(raw - base_shifts[key], 4)
        excess[s] = d
    return base_shifts, excess


def _eval_series_13ch(
    suspects: List[str],
    gt: str,
    ch_claims: Dict[int, List[SuspectSceneClaim]],
    ch_edges: Dict[int, List[CharacterEdge]],
    name_excess: Dict[str, Dict[str, float]] | None = None,
) -> Dict[str, Any]:
    cum_claims: List[SuspectSceneClaim] = []
    cum_edges: List[CharacterEdge] = []
    rows = []
    culp_means_pT, inno_means_pT = [], []
    culp_motive_pT, inno_motive_pT = [], []
    culp_opp_pT, inno_opp_pT = [], []
    unsat = 0

    for ci in range(1, 14):
        for cl in ch_claims.get(ci, []):
            pm, pv, po = cl.p_means, cl.p_motive, cl.p_opp
            if name_excess is not None and cl.suspect in name_excess:
                pm = _shift_triple(pm, name_excess[cl.suspect]["means"])
                pv = _shift_triple(pv, name_excess[cl.suspect]["motive"])
                po = _shift_triple(po, name_excess[cl.suspect]["opp"])
            cum_claims.append(
                SuspectSceneClaim(
                    scene_idx=cl.scene_idx,
                    suspect=cl.suspect,
                    speaker_is_self=cl.speaker_is_self,
                    p_means=pm,
                    p_motive=pv,
                    p_opp=po,
                    quote=cl.quote,
                )
            )
            if cl.suspect == gt:
                culp_means_pT.append(pm[1])
                culp_motive_pT.append(pv[1])
                culp_opp_pT.append(po[1])
            else:
                inno_means_pT.append(pm[1])
                inno_motive_pT.append(pv[1])
                inno_opp_pT.append(po[1])
        for e in ch_edges.get(ci, []):
            if e.src in suspects and e.dst in suspects:
                cum_edges.append(e)

        r_sb = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges)
        r_nr = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges, recency_gamma=1.0)
        r_nl = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges, lam_lie_per_claim=1e6)
        cnts = {s: sum(1 for c in cum_claims if c.suspect == s) for s in suspects}
        hs_contrad = {
            s: sum(
                1 for c in cum_claims if c.suspect == s
                for tr in (c.p_means, c.p_motive, c.p_opp) if int(np.argmax(tr)) == 0
            )
            for s in suspects
        }
        _, hs_st = hard_sat_whodunit(suspects, cum_claims)
        if hs_st == "unsat":
            unsat += 1
        rows.append({
            "chapter": ci,
            "softbus_rank": [x["suspect"] for x in r_sb["single_ranking"]].index(gt) + 1,
            "no_recency_rank": [x["suspect"] for x in r_nr["single_ranking"]].index(gt) + 1,
            "no_lie_rank": [x["suspect"] for x in r_nl["single_ranking"]].index(gt) + 1,
            "mention_freq_rank": sorted(suspects, key=lambda s: (-cnts[s], s)).index(gt) + 1,
            "hard_sat_rank": sorted(suspects, key=lambda s: (hs_contrad[s], s)).index(gt) + 1,
            "hard_sat_status": hs_st,
        })

    half = len(rows) // 2  # 6 -> second half = Ch. 7..13 (indices 6..12), identical to v5!
    summary = {}
    for k in ("softbus_rank", "no_recency_rank", "no_lie_rank", "mention_freq_rank", "hard_sat_rank"):
        rs = [r[k] for r in rows]
        summary[k] = {
            "final_rank": int(rs[-1]),
            "mrr_all": round(float(np.mean([1.0 / r for r in rs])), 4),
            "mrr_second_half": round(float(np.mean([1.0 / r for r in rs[half:]])), 4),
            "chapters_at_rank1": int(sum(1 for r in rs if r == 1)),
        }
    summary["hard_sat_unsat_chapters"] = int(unsat)
    summary["n_claims"] = len(cum_claims)
    summary["mean_posteriors_pT"] = {
        "culprit_means": round(float(np.mean(culp_means_pT)), 4),
        "innocent_means": round(float(np.mean(inno_means_pT)), 4),
        "culprit_motive": round(float(np.mean(culp_motive_pT)), 4),
        "innocent_motive": round(float(np.mean(inno_motive_pT)), 4),
        "culprit_opp": round(float(np.mean(culp_opp_pT)), 4),
        "innocent_opp": round(float(np.mean(inno_opp_pT)), 4),
    }
    summary["softbus_rank_curve"] = [r["softbus_rank"] for r in rows]
    return summary


def _load_cached_cartridges(cart_dir: Path) -> Tuple[Dict[int, List[SuspectSceneClaim]], Dict[int, List[CharacterEdge]]]:
    claims: Dict[int, List[SuspectSceneClaim]] = {}
    edges: Dict[int, List[CharacterEdge]] = {}
    for ci in range(1, 14):
        raw = json.loads((cart_dir / f"ch_{ci:02d}.json").read_text(encoding="utf-8"))
        claims[ci] = [
            SuspectSceneClaim(
                int(c["scene_idx"]), c["suspect"], float(c["speaker_is_self"]),
                tuple(c["p_means"]), tuple(c["p_motive"]), tuple(c["p_opp"]), c.get("quote", ""),
            )
            for c in raw["suspect_claims"]
        ]
        edges[ci] = [
            CharacterEdge(
                int(e["chapter_idx"]), e["src"], e["dst"], e["relation"], float(e["confidence"]), e.get("quote", ""),
            )
            for e in raw["edges"]
        ]
    return claims, edges


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading {QWEN17B}...", flush=True)
    model, tok = lm_load(QWEN17B)
    abc_ids = [get_single_token_id(tok, x) for x in ("A", "B", "C")]
    yn_ids = [get_single_token_id(tok, x) for x in ("No", "Yes")]

    # Part 1: Verify exact baselines & evaluate Name-Only Prior Centering on Ch. 1..13
    print("\n=== Part 1: Cached Styles Ch. 1..13 + Name-Only Prior Centering ===", flush=True)
    orig_claims, orig_edges = _load_cached_cartridges(CART_ROOT / "styles_cartridges")
    anon_claims, anon_edges = _load_cached_cartridges(CART_ROOT / "styles_anon_cartridges")

    orig_base = _eval_series_13ch(ORIG_SUSPECTS, ORIG_GT, orig_claims, orig_edges, None)
    anon_base = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, anon_claims, anon_edges, None)
    print(f"  Verify ORIG baseline: MRR2={orig_base['softbus_rank']['mrr_second_half']} final=#{orig_base['softbus_rank']['final_rank']} (expected ~0.929/#1)", flush=True)
    print(f"  Verify ANON baseline: MRR2={anon_base['softbus_rank']['mrr_second_half']} final=#{anon_base['softbus_rank']['final_rank']} (expected ~0.159/#7)", flush=True)

    _, orig_excess = _compute_shifts(model, tok, abc_ids, ORIG_SUSPECTS, local_fact=False)
    _, anon_excess = _compute_shifts(model, tok, abc_ids, ANON_SUSPECTS, local_fact=False)
    orig_nc = _eval_series_13ch(ORIG_SUSPECTS, ORIG_GT, orig_claims, orig_edges, orig_excess)
    anon_nc = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, anon_claims, anon_edges, anon_excess)
    print(f"  ORIG + Name-Prior Cent.: MRR2={orig_nc['softbus_rank']['mrr_second_half']} final=#{orig_nc['softbus_rank']['final_rank']}", flush=True)
    print(f"  ANON + Name-Prior Cent.: MRR2={anon_nc['softbus_rank']['mrr_second_half']} final=#{anon_nc['softbus_rank']['final_rank']}", flush=True)

    # Part 2: Full 13-ch Anonymized Styles under Strict Local-Fact Prompt (Shared-Prefix KV-Cache!)
    print("\n=== Part 2: Full 13-ch Anonymized Styles — Strict Local-Fact Prompt (NO Coref.) ===", flush=True)
    local_base_shifts, local_excess = _compute_shifts(model, tok, abc_ids, ANON_SUSPECTS, local_fact=True)
    print("  Local-Fact null shifts:", {k: round(v, 4) for k, v in local_base_shifts.items()}, flush=True)

    raw_text = NOVEL_PATH.read_text(encoding="utf-8", errors="replace")
    chapters = [(ci, anonymize_text(title), anonymize_text(body)) for ci, title, body in parse_chapters(raw_text)]
    full_anon = "\n".join(b for _, _, b in chapters)
    leaks = {w: len(re.findall(rf"\b{re.escape(w)}\b", full_anon, flags=re.I)) for w in FORBIDDEN_ORIGINALS}
    assert all(v == 0 for v in leaks.values()), f"Anonymization leaks: {leaks}"

    local_claims: Dict[int, List[SuspectSceneClaim]] = {}
    t_ext = time.perf_counter()
    for ci, _, body in chapters:
        tc0 = time.perf_counter()
        scenes = chunk_chapter_scenes(body, target_words=400)
        ch_cl: List[SuspectSceneClaim] = []
        for si, sc in enumerate(scenes):
            present = [s for s in _detect_anon(sc) if s in ANON_SUSPECTS]
            if not present:
                continue
            head = f"Passage:\n{sc}\n\n"
            prompt_specs = []
            for sus in present:
                u_self = (
                    head
                    + f"Question: Is the evidence about {sus} in this excerpt mainly {sus}'s own spoken claim, "
                    f"excuse, or denial (Yes), rather than objective literal facts, forensics, or third-party observations (No)?\n"
                    f"Answer Yes or No:"
                )
                prompt_specs.append((sus, "self", tok.encode(format_chat_prompt(tok, u_self, SYS_SELF), add_special_tokens=False), yn_ids))
                for key, desc, short in MM_ATTR_SPECS:
                    u_lf = head + _make_local_fact_suffix(sus, desc, short)
                    prompt_specs.append((sus, key, tok.encode(format_chat_prompt(tok, u_lf, SYS_LOCAL), add_special_tokens=False), abc_ids))

            # Separate self-system prompts from local-fact prompts so prefix KV hits maximum length
            scores: Dict[Tuple[str, str], np.ndarray] = {}
            lf_specs = [ps for ps in prompt_specs if ps[1] != "self"]
            sf_specs = [ps for ps in prompt_specs if ps[1] == "self"]
            for grp in (lf_specs, sf_specs):
                if not grp:
                    continue
                pref, sufs = split_common_prefix([ps[2] for ps in grp])
                if len(pref) >= 8 and len(grp) >= 2:
                    cache, plen = prefill_prefix(model, pref)
                    for (sus, kind, _, cids), suf in zip(grp, sufs):
                        scores[(sus, kind)] = score_suffix_cached(model, cache, plen, suf, cids)
                else:
                    for sus, kind, ids, cids in grp:
                        scores[(sus, kind)] = score_full_unshared(model, ids, cids)

            for sus in present:
                w_self = float(_softmax_np(scores[(sus, "self")])[1])
                triples = {}
                for key in ("means", "motive", "opp"):
                    lg = scores[(sus, key)]
                    sh = float(local_base_shifts[key])
                    probs = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
                    triples[key] = (float(probs[1]), float(probs[0]), float(probs[2]))
                ch_cl.append(SuspectSceneClaim(
                    scene_idx=ci * 100 + si,
                    suspect=sus,
                    speaker_is_self=w_self,
                    p_means=triples["means"],
                    p_motive=triples["motive"],
                    p_opp=triples["opp"],
                    quote=re.sub(r"\s+", " ", sc)[:160],
                ))
        local_claims[ci] = ch_cl
        print(f"  [Local-Fact Ch.{ci:02d}] claims={len(ch_cl)} ({time.perf_counter()-tc0:.1f}s)", flush=True)

    ext_elapsed = round(time.perf_counter() - t_ext, 1)
    # Reuse zero edges (pure literal scene facts) and also report with anon_edges for exact ablation
    anon_local = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, local_claims, {}, None)
    anon_local_nc = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, local_claims, {}, local_excess)
    anon_local_with_edges = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, local_claims, anon_edges, None)
    anon_no_edges = _eval_series_13ch(ANON_SUSPECTS, ANON_GT, anon_claims, {}, None)
    print(f"  ANON global (no edges)       : MRR2={anon_no_edges['softbus_rank']['mrr_second_half']} final=#{anon_no_edges['softbus_rank']['final_rank']}", flush=True)
    print(f"  ANON local-fact (no edges)   : MRR2={anon_local['softbus_rank']['mrr_second_half']} final=#{anon_local['softbus_rank']['final_rank']}", flush=True)
    print(f"  ANON local-fact + Name-Cent. : MRR2={anon_local_nc['softbus_rank']['mrr_second_half']} final=#{anon_local_nc['softbus_rank']['final_rank']}", flush=True)
    print(f"  ANON local-fact (with edges) : MRR2={anon_local_with_edges['softbus_rank']['mrr_second_half']} final=#{anon_local_with_edges['softbus_rank']['final_rank']}", flush=True)

    payload = {
        "model": "Qwen3-1.7B",
        "residual_original_leaks": leaks,
        "local_fact_null_shifts": {k: round(v, 4) for k, v in local_base_shifts.items()},
        "name_prior_excess_global": {"orig": orig_excess, "anon": anon_excess},
        "name_prior_excess_local": {"anon": local_excess},
        "styles_orig_global": orig_base,
        "styles_orig_name_centered": orig_nc,
        "styles_anon_global": anon_base,
        "styles_anon_name_centered": anon_nc,
        "styles_anon_global_no_edges": anon_no_edges,
        "styles_anon_local_fact": anon_local,
        "styles_anon_local_fact_name_centered": anon_local_nc,
        "styles_anon_local_fact_with_edges": anon_local_with_edges,
        "extract_elapsed_s": ext_elapsed,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} ({payload['total_elapsed_s']}s)", flush=True)
    del model, tok
    mx.clear_cache()
    gc.collect()


if __name__ == "__main__":
    main()
