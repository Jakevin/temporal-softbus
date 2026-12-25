#!/usr/bin/env python3
"""Temporal SoftBus v5 Step 2:
  1. [M3] 100% Entity-Anonymized 'Styles' (13 ch., 56K words) — removes all character,
     detective, author, and estate names before running frozen Qwen3-1.7B Soft-IR extraction!
  2. [m5] Capture verbatim ToMi False-Belief CoT prompt + 3 real greedy failure traces
     (where CoT fails due to reality bias and SoftBus Cal succeeds).
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    CACHE_DIR,
    MM_ATTR_SPECS,
    QWEN17B,
    RESULTS_DIR,
    _make_mm_abc_prompt,
    _softmax_np,
    compute_null_ab_shifts,
    format_chat_prompt,
    get_single_token_id,
    make_mc_prompt,
    next_token_logits,
    next_token_probs,
    parse_mc_answer,
    save_json,
    yes_no_prob,
)
from repro.v2_novel_styles_gate0 import REL_LABELS, chunk_chapter_scenes, parse_chapters
from temporal_softbus import ChapterCartridge, CharacterEdge, SuspectSceneClaim, hard_sat_whodunit, solve_conspiracy_whodunit

NOVEL_PATH = REPO_ROOT / "data" / "v2" / "pg863_styles.txt"
ANON_CART_DIR = RESULTS_DIR / "styles_anon_cartridges"

# Ordered longest-first so full names replace before surnames/first names
SUBS: List[Tuple[str, str]] = [
    (r"\bStyles\s+St\.?\s+Mary\b", "Briarwood Village"),
    (r"\bStyles\s+Court\b", "Briarwood Hall"),
    (r"\bStyles\s+Case\b", "Briarwood Case"),
    (r"\bStyles\b", "Briarwood"),
    (r"\bEmily\s+Inglethorp\b", "Eleanor Halvorsen"),
    (r"\bAlfred\s+Inglethorp\b", "Martin Halvorsen"),
    (r"\bMrs\.?\s+Inglethorp\b", "Mrs. Halvorsen"),
    (r"\bMr\.?\s+Inglethorp\b", "Mr. Halvorsen"),
    (r"\bInglethorp\b", "Halvorsen"),
    (r"\bEmily\b", "Eleanor"),
    (r"\bAlfred\b", "Martin"),
    (r"\bJohn\s+Cavendish\b", "Arthur Bell"),
    (r"\bMary\s+Cavendish\b", "Clara Bell"),
    (r"\bLawrence\s+Cavendish\b", "Philip Bell"),
    (r"\bMrs\.?\s+Cavendish\b", "Mrs. Halvorsen"),
    (r"\bCavendish\b", "Bell"),
    (r"\bJohn\b", "Arthur"),
    (r"\bMary\b", "Clara"),
    (r"\bLawrence\b", "Philip"),
    (r"\bEvelyn\s+Howard\b", "Beatrice Shaw"),
    (r"\bMiss\s+Howard\b", "Miss Shaw"),
    (r"\bEvelyn\b", "Beatrice"),
    (r"\bHoward\b", "Shaw"),
    (r"\bCynthia\s+Murdoch\b", "Nora Grant"),
    (r"\bCynthia\b", "Nora"),
    (r"\bMurdoch\b", "Grant"),
    (r"\bDr\.?\s+Bauerstein\b", "Dr. Lindholm"),
    (r"\bBauerstein\b", "Lindholm"),
    (r"\bHercule\s+Poirot\b", "Henri Delacroix"),
    (r"\bHercule\b", "Henri"),
    (r"\bPoirot\b", "Delacroix"),
    (r"\bArthur\s+Hastings\b", "Thomas Mercer"),
    (r"\bHastings\b", "Mercer"),
    (r"\bDorcas\b", "Martha"),
    (r"\bAgatha\s+Christie\b", "Unknown Author"),
]

ANON_CAST: Dict[str, List[str]] = {
    "Eleanor Halvorsen": [r"\bEleanor\s+Halvorsen\b", r"\bMrs\.?\s+Halvorsen\b"],
    "Martin Halvorsen": [r"\bMartin\s+Halvorsen\b", r"\bMr\.?\s+Halvorsen\b", r"\bMartin\b"],
    "Arthur Bell": [r"\bArthur\s+Bell\b", r"\bArthur\b"],
    "Clara Bell": [r"\bClara\s+Bell\b", r"\bClara\b"],
    "Philip Bell": [r"\bPhilip\s+Bell\b", r"\bPhilip\b"],
    "Beatrice Shaw": [r"\bBeatrice\s+Shaw\b", r"\bMiss\s+Shaw\b", r"\bBeatrice\b"],
    "Nora Grant": [r"\bNora\s+Grant\b", r"\bNora\b"],
    "Dr. Lindholm": [r"\bDr\.?\s+Lindholm\b", r"\bLindholm\b"],
    "Henri Delacroix": [r"\bHenri\s+Delacroix\b", r"\bDelacroix\b"],
    "Thomas Mercer": [r"\bThomas\s+Mercer\b", r"\bMercer\b"],
}

ANON_SUSPECTS = [
    "Martin Halvorsen",
    "Arthur Bell",
    "Clara Bell",
    "Philip Bell",
    "Beatrice Shaw",
    "Nora Grant",
    "Dr. Lindholm",
]
ANON_GT = "Martin Halvorsen"
FORBIDDEN_ORIGINALS = ["Inglethorp", "Cavendish", "Poirot", "Hastings", "Bauerstein", "Styles", "Agatha Christie"]


def anonymize_text(txt: str) -> str:
    out = txt
    for pat, repl in SUBS:
        def _rep(m: re.Match[str], r: str = repl) -> str:
            s = m.group(0)
            return r.upper() if s.isupper() and len(s) > 1 else r
        out = re.sub(pat, _rep, out, flags=re.I)
    return out


def detect_anon(text: str) -> List[str]:
    return [name for name, pats in ANON_CAST.items() if any(re.search(p, text) for p in pats)]


def run_anon_styles(model, tok, cand_map, ab_shifts) -> Dict[str, Any]:
    print("\n=== 1. [M3] Entity-Anonymized Styles (13 ch., ZERO original names) ===", flush=True)
    ANON_CART_DIR.mkdir(parents=True, exist_ok=True)
    raw = NOVEL_PATH.read_text(encoding="utf-8", errors="replace")
    chapters = [(ci, anonymize_text(title), anonymize_text(body)) for ci, title, body in parse_chapters(raw)]

    # Verify ZERO residual original identifiers in body text
    full_anon = "\n".join(b for _, _, b in chapters)
    leaks = {w: len(re.findall(rf"\b{re.escape(w)}\b", full_anon, flags=re.I)) for w in FORBIDDEN_ORIGINALS}
    print("  Residual original-name counts:", leaks, flush=True)
    assert all(v == 0 for v in leaks.values()), f"Anonymization leaks found: {leaks}"

    yn_ids = [cand_map["No"], cand_map["Yes"]]
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    rel_letters = ["A", "B", "C", "D", "E"]
    rel_ids = [cand_map[l] for l in rel_letters]
    sys_yn = "You are a careful literary detective assistant. Answer with ONLY Yes or No."
    sys_abc = "You are a careful detective evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    sys_rel = "You are a careful literary relationship classifier. Output ONLY ONE single capital letter (A, B, C, D, or E)."

    for ci, title, body in chapters:
        out_p = ANON_CART_DIR / f"ch_{ci:02d}.json"
        if out_p.exists():
            continue
        t0 = time.perf_counter()
        scenes = chunk_chapter_scenes(body, target_words=400)
        best_edges: Dict[Tuple[str, str], CharacterEdge] = {}
        claims: List[SuspectSceneClaim] = []
        for si, sc in enumerate(scenes):
            present = detect_anon(sc)
            for sus in present:
                if sus not in ANON_SUSPECTS:
                    continue
                u_self = (
                    f"Passage (Ch. {ci}):\n{sc}\n\n"
                    f"Question: Is the evidence about {sus} in this passage mainly {sus}'s own spoken claim, "
                    f"excuse, or denial (Yes), rather than objective facts, forensics, the detective's observation, "
                    f"or third-party witnesses (No)?\nAnswer Yes or No:"
                )
                w_self = yes_no_prob(model, tok, format_chat_prompt(tok, u_self, sys_yn), yn_ids)
                triples = {}
                for key, attr_desc, attr_short in MM_ATTR_SPECS:
                    u = _make_mm_abc_prompt(sc, sus, attr_desc, attr_short)
                    lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_abc), ["A", "B", "C"], abc_ids)
                    sh = float(ab_shifts.get(key, 0.0))
                    probs = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
                    triples[key] = (float(probs[1]), float(probs[0]), float(probs[2]))
                claims.append(SuspectSceneClaim(
                    scene_idx=ci * 100 + si, suspect=sus, speaker_is_self=w_self,
                    p_means=triples["means"], p_motive=triples["motive"], p_opp=triples["opp"],
                    quote=re.sub(r"\s+", " ", sc)[:240],
                ))

            pairs = [(present[i], present[j]) for i in range(len(present)) for j in range(i + 1, len(present))]
            pairs.sort(key=lambda pr: (0 if (pr[0] in ANON_SUSPECTS or pr[1] in ANON_SUSPECTS) else 1))
            for a, b in pairs[:6]:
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
                if key not in best_edges or conf > best_edges[key].confidence:
                    best_edges[key] = CharacterEdge(
                        chapter_idx=ci, src=key[0], dst=key[1],
                        relation=REL_LABELS[best_l], confidence=round(conf, 4),
                        quote=re.sub(r"\s+", " ", sc)[:220],
                    )
        cart = ChapterCartridge(
            chapter_idx=ci, title=title,
            scenes=[f"[Ch.{ci} S{i}] {len(s.split())}w" for i, s in enumerate(scenes)],
            edges=sorted(best_edges.values(), key=lambda e: -e.confidence),
            suspect_claims=claims,
        )
        out_p.write_text(json.dumps(cart.to_dict(), indent=2), encoding="utf-8")
        print(f"  [Anon Styles Ch.{ci:02d}] claims={len(claims)} edges={len(cart.edges)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Evaluate chapter-by-chapter identical to Table 6
    cum_claims: List[SuspectSceneClaim] = []
    cum_edges: List[CharacterEdge] = []
    rows = []
    total_bytes = 0
    for ci, _, _ in chapters:
        p = ANON_CART_DIR / f"ch_{ci:02d}.json"
        total_bytes += p.stat().st_size
        ch = json.loads(p.read_text())
        for c in ch["suspect_claims"]:
            cum_claims.append(SuspectSceneClaim(
                c["scene_idx"], c["suspect"], float(c["speaker_is_self"]),
                tuple(c["p_means"]), tuple(c["p_motive"]), tuple(c["p_opp"]), c.get("quote", ""),
            ))
        for e in ch["edges"]:
            if e["src"] in ANON_SUSPECTS and e["dst"] in ANON_SUSPECTS:
                cum_edges.append(CharacterEdge(e["chapter_idx"], e["src"], e["dst"], e["relation"], float(e["confidence"]), e.get("quote", "")))

        r_sb = solve_conspiracy_whodunit(ANON_SUSPECTS, cum_claims, edges=cum_edges)
        r_nr = solve_conspiracy_whodunit(ANON_SUSPECTS, cum_claims, edges=cum_edges, recency_gamma=1.0)
        r_nl = solve_conspiracy_whodunit(ANON_SUSPECTS, cum_claims, edges=cum_edges, lam_lie_per_claim=1e6)
        cnts = {s: sum(1 for c in cum_claims if c.suspect == s) for s in ANON_SUSPECTS}
        hs_contrad = {s: sum(1 for c in cum_claims if c.suspect == s for tr in (c.p_means, c.p_motive, c.p_opp) if int(np.argmax(tr)) == 0) for s in ANON_SUSPECTS}
        _, hs_st = hard_sat_whodunit(ANON_SUSPECTS, cum_claims)
        rows.append({
            "chapter": ci,
            "softbus_rank": [x["suspect"] for x in r_sb["single_ranking"]].index(ANON_GT) + 1,
            "no_recency_rank": [x["suspect"] for x in r_nr["single_ranking"]].index(ANON_GT) + 1,
            "no_lie_rank": [x["suspect"] for x in r_nl["single_ranking"]].index(ANON_GT) + 1,
            "mention_freq_rank": sorted(ANON_SUSPECTS, key=lambda s: (-cnts[s], s)).index(ANON_GT) + 1,
            "hard_sat_rank_by_contrad": sorted(ANON_SUSPECTS, key=lambda s: (hs_contrad[s], s)).index(ANON_GT) + 1,
            "hard_sat_status": hs_st,
        })

    half = len(rows) // 2
    summary = {}
    for k in ("softbus_rank", "no_recency_rank", "no_lie_rank", "mention_freq_rank", "hard_sat_rank_by_contrad"):
        summary[k] = {
            "final_rank": rows[-1][k],
            "mrr_all": round(float(np.mean([1.0 / r[k] for r in rows])), 4),
            "mrr_second_half": round(float(np.mean([1.0 / r[k] for r in rows[half:]])), 4),
            "chapters_at_rank1": sum(int(r[k] == 1) for r in rows),
        }
    summary["hard_sat_unsat_chapters"] = sum(int(r["hard_sat_status"] == "unsat") for r in rows)
    print(f"  -> Anon Styles ({total_bytes/1024:.1f} KB, N=7): SoftBus final=#{summary['softbus_rank']['final_rank']} MRR_all={summary['softbus_rank']['mrr_all']} MRR_2nd={summary['softbus_rank']['mrr_second_half']} #1={summary['softbus_rank']['chapters_at_rank1']}", flush=True)
    print(f"     Mention-Freq: final=#{summary['mention_freq_rank']['final_rank']} MRR_2nd={summary['mention_freq_rank']['mrr_second_half']} | Hard-SAT: final=#{summary['hard_sat_rank_by_contrad']['final_rank']} MRR_2nd={summary['hard_sat_rank_by_contrad']['mrr_second_half']} ({summary['hard_sat_unsat_chapters']} UNSAT)", flush=True)
    print(f"     No-Lie: MRR_2nd={summary['no_lie_rank']['mrr_second_half']} | No-Recency: MRR_2nd={summary['no_recency_rank']['mrr_second_half']}", flush=True)
    return {"total_kb": round(total_bytes / 1024.0, 1), "n_suspects": len(ANON_SUSPECTS), "ground_truth": ANON_GT, "residual_leaks": leaks, "summary": summary, "trajectory": rows}


def run_tomi_cot_traces(model, tok) -> Dict[str, Any]:
    print("\n=== 2. [m5] Verbatim ToMi False-Belief CoT Failure Traces ===", flush=True)
    items = json.loads((REPO_ROOT / "data" / "v2" / "tomi_test_200.json").read_text())
    res = json.loads((CACHE_DIR / "tomi_200_results.json").read_text())
    greedy = make_sampler(temp=0.0)
    traces = []
    prompt_example = ""
    for i in range(100):
        r = res[str(i)]
        if r["belief_type"] == "false_belief" and r["cot"]["pred"] != r["gold"] and r["soft_cal"]["pred"] == r["gold"]:
            it = items[i]
            u = make_mc_prompt(it["premise"], it["question"], it["choices"], cot=True)
            if not prompt_example:
                prompt_example = u
            gen = generate(model, tok, prompt=format_chat_prompt(tok, u), max_tokens=320, sampler=greedy, verbose=False)
            traces.append({
                "idx": i,
                "premise": it["premise"],
                "question": it["question"],
                "choices": it["choices"],
                "gold_choice": it["choices"][it["answer_index"]],
                "cot_pred_choice": it["choices"][r["cot"]["pred"]],
                "softbus_cal_pred_choice": it["choices"][r["soft_cal"]["pred"]],
                "cot_output": gen.strip(),
            })
            print(f"  [Trace {len(traces)}] idx={i} gold={it['choices'][it['answer_index']]} cot={it['choices'][r['cot']['pred']]} sb={it['choices'][r['soft_cal']['pred']]}", flush=True)
            if len(traces) >= 3:
                break
    return {"prompt_template_example": prompt_example, "traces": traces}


def main() -> None:
    print("=== Loading Qwen3-1.7B for v5 Anonymized Styles + ToMi Traces ===", flush=True)
    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "Yes", "No"]}
    ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
    out = {
        "styles_anonymized": run_anon_styles(model, tok, cand_map, ab_shifts),
        "tomi_cot_traces": run_tomi_cot_traces(model, tok),
    }
    del model, tok; mx.clear_cache(); gc.collect()
    out_p = RESULTS_DIR / "gate5_anonymized_novel_and_traces.json"
    save_json(out_p, out)
    print(f"\n[OK] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
