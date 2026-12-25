#!/usr/bin/env python3
"""Gate 6C:
  1. Exact Shared-Prefix KV-Cache Compile Acceleration Benchmark (n=24 each: OP, MM, TA)
     using mlx_lm.models.cache.make_prompt_cache + trim_prompt_cache (zero approximation!).
  2. Coreference + Rolling-Context Rescue Audit on 100% Entity-Anonymized 'Styles'
     (13 ch., 0 original-name leaks!) to separate pure pretraining memorization from
     window/coreference truncation.
  3. 100% Contamination-Free Multi-Chapter Detective Benchmark ('CleanWhodunit-8x12'):
     8 freshly authored 12-chapter, 6-suspect mysteries (saves clean_whodunit_8x12.json)
     compiled with frozen Qwen3-1.7B via Shared-Prefix KV-Cache and evaluated across
     SoftBus, Mention-Frequency, Hard-SAT, No-Recency, and No-Lie.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load as lm_load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

TSB_ROOT = Path(__file__).resolve().parent.parent
import os
SB_ROOT = Path(os.environ.get("TEMPORAL_SOFTBUS_DATA_ROOT", str(TSB_ROOT)))
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_musr_gate0 import (
    MM_ATTR_SPECS,
    QWEN17B,
    _make_mm_abc_prompt,
    _softmax_np,
    chunk_mm_scenes,
    compute_null_ab_shifts,
    format_chat_prompt,
    get_single_token_id,
    load_musr_rows,
    object_mentioned_in_scene,
    parse_op_question,
    split_paragraphs,
)
from repro.v2_musr_team_gate1 import parse_ta_choice
from repro.v2_novel_styles_gate0 import REL_LABELS, chunk_chapter_scenes, parse_chapters
from repro.v5_anonymized_novel_and_tomi_traces import (
    ANON_CAST,
    ANON_GT,
    ANON_SUSPECTS,
    FORBIDDEN_ORIGINALS,
    NOVEL_PATH,
    anonymize_text,
)
from temporal_softbus import (
    CharacterEdge,
    SuspectSceneClaim,
    hard_sat_whodunit,
    solve_conspiracy_whodunit,
)

OUT_JSON = TSB_ROOT / "data" / "results" / "gate6_prefix_kv_and_clean_novels.json"
CLEAN_DATA_JSON = TSB_ROOT / "data" / "clean_whodunit_8x12.json"
STYLES_ANON_COREF_DIR = TSB_ROOT / "data" / "results" / "styles_anon_coref_cartridges"


# ---------------------------------------------------------------------------
# Shared-Prefix KV-Cache Helper (Exact prefix reuse via trim_prompt_cache)
# ---------------------------------------------------------------------------

def prefill_prefix(model: Any, prefix_ids: List[int]) -> Tuple[List[Any], int]:
    """Run forward pass once over shared prefix tokens; return (cache, prefix_len)."""
    cache = make_prompt_cache(model)
    x = mx.array([prefix_ids], dtype=mx.int32)
    _ = model(x, cache=cache)
    mx.eval([c.state for c in cache if hasattr(c, "state")])
    return cache, len(prefix_ids)


def score_suffix_cached(
    model: Any,
    cache: List[Any],
    prefix_len: int,
    suffix_ids: List[int],
    cand_ids: Sequence[int],
) -> np.ndarray:
    """Score candidate next-token logits for suffix_ids reusing prefix KV-cache, then trim back."""
    x = mx.array([suffix_ids], dtype=mx.int32)
    logits = model(x, cache=cache)[0, -1, :]
    sel = logits[mx.array(list(cand_ids), dtype=mx.int32)].astype(mx.float32)
    mx.eval(sel)
    out = np.array(sel.tolist(), dtype=np.float32)
    trim_prompt_cache(cache, len(suffix_ids))
    return out


def score_full_unshared(model: Any, ids: List[int], cand_ids: Sequence[int]) -> np.ndarray:
    x = mx.array([ids], dtype=mx.int32)
    logits = model(x)[0, -1, :]
    sel = logits[mx.array(list(cand_ids), dtype=mx.int32)].astype(mx.float32)
    mx.eval(sel)
    return np.array(sel.tolist(), dtype=np.float32)


def split_common_prefix(seqs: List[List[int]]) -> Tuple[List[int], List[List[int]]]:
    """Find exact longest common token prefix across a batch of prompts."""
    min_len = min(len(s) for s in seqs)
    k = 0
    while k < min_len - 1:
        t0 = seqs[0][k]
        if all(s[k] == t0 for s in seqs[1:]):
            k += 1
        else:
            break
    # Keep at least 1 token in every suffix so model(suffix) is non-empty
    return seqs[0][:k], [s[k:] for s in seqs]


# ---------------------------------------------------------------------------
# 1. Exact Shared-Prefix KV-Cache Speedup Benchmark (n=24 each: OP, MM, TA)
# ---------------------------------------------------------------------------

def run_prefix_kv_benchmark(model: Any, tok: Any, cand_map: Dict[str, int]) -> Dict[str, Any]:
    print("\n=== 1. Shared-Prefix KV-Cache Compile Benchmark (n=24 each: OP, MM, TA) ===", flush=True)
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    let_ids = [cand_map[l] for l in "ABCDE"]
    out: Dict[str, Any] = {}

    def _bench_groups(label: str, groups: List[List[Tuple[List[int], List[int]]]]) -> Dict[str, Any]:
        # Warmup first group
        p0, s0 = split_common_prefix([x[0] for x in groups[0]])
        if len(p0) > 4:
            c, pl = prefill_prefix(model, p0)
            for suf, cids in zip(s0, [x[1] for x in groups[0]]):
                _ = score_suffix_cached(model, c, pl, suf, cids)
        _ = score_full_unshared(model, groups[0][0][0], groups[0][0][1])

        t_un, t_ca = 0.0, 0.0
        pdiffs, ldiffs = [], []
        agree = 0
        n_probes = 0
        for g in groups:
            # Unshared timing & probs
            u_lgs, u_probs = [], []
            tu0 = time.perf_counter()
            for ids, cids in g:
                lg = score_full_unshared(model, ids, cids)
                u_lgs.append(lg)
                u_probs.append(_softmax_np(lg))
            t_un += time.perf_counter() - tu0

            # Shared-Prefix KV timing & probs
            pref, sufs = split_common_prefix([x[0] for x in g])
            tc0 = time.perf_counter()
            c_lgs, c_probs = [], []
            if len(pref) >= 8 and len(g) >= 2:
                cache, plen = prefill_prefix(model, pref)
                for suf, (_, cids) in zip(sufs, g):
                    lg = score_suffix_cached(model, cache, plen, suf, cids)
                    c_lgs.append(lg)
                    c_probs.append(_softmax_np(lg))
            else:
                for ids, cids in g:
                    lg = score_full_unshared(model, ids, cids)
                    c_lgs.append(lg)
                    c_probs.append(_softmax_np(lg))
            t_ca += time.perf_counter() - tc0

            for lu, lc, pu, pc in zip(u_lgs, c_lgs, u_probs, c_probs):
                pdiffs.append(float(np.max(np.abs(pu - pc))))
                ldiffs.append(float(np.max(np.abs(lu - lc))))
                agree += int(int(np.argmax(pu)) == int(np.argmax(pc)))
                n_probes += 1
        return {
            "n_groups": len(groups),
            "n_probes": n_probes,
            "unshared_ms_per_story": round(1000.0 * t_un / 24.0, 1),
            "cached_ms_per_story": round(1000.0 * t_ca / 24.0, 1),
            "speedup_x": round(t_un / max(t_ca, 1e-9), 2),
            "mean_prob_diff": round(float(np.mean(pdiffs)), 5),
            "median_prob_diff": round(float(np.median(pdiffs)), 5),
            "max_prob_diff": round(float(np.max(pdiffs)), 5),
            "mean_max_logit_diff": round(float(np.mean(ldiffs)), 4),
            "argmax_agree_pct": round(100.0 * agree / max(n_probes, 1), 2),
        }

    # OP (n=24 stories, 4 probes/active scene sharing system + scene text!)
    op_rows = load_musr_rows("object_placements.csv")[16:40]
    sys_op = "You are a precise narrative state tracker. Follow instructions strictly."
    op_groups: List[List[Tuple[List[int], List[int]]]] = []
    for row in op_rows:
        agent, obj = parse_op_question(row["question"])
        locs = row["choices"]
        opts = "\n".join(f"{'ABCDE'[i]}) {c}" for i, c in enumerate(locs))
        lids = let_ids[:len(locs)]
        for para in split_paragraphs(row["narrative"]):
            if not object_mentioned_in_scene(obj, para):
                continue
            head = f"Scene:\n{para}\n\n"
            prompts = [
                (tok.encode(format_chat_prompt(tok, head + f"Does this scene state where '{obj}' is placed or moved? Answer Yes or No.", sys_op), add_special_tokens=False), yn_ids),
                (tok.encode(format_chat_prompt(tok, head + f"Where is '{obj}' placed/moved?\n{opts}\nOutput ONE letter.", sys_op), add_special_tokens=False), lids),
                (tok.encode(format_chat_prompt(tok, head + f"Does '{agent}' observe or learn where '{obj}' is? Answer Yes or No.", sys_op), add_special_tokens=False), yn_ids),
                (tok.encode(format_chat_prompt(tok, head + f"Where does '{agent}' learn '{obj}' is?\n{opts}\nOutput ONE letter.", sys_op), add_special_tokens=False), lids),
            ]
            op_groups.append(prompts)
    out["op"] = _bench_groups("OP", op_groups)
    print("  [OP KV]", out["op"], flush=True)

    # MM (n=24 stories, 4 probes per (scene, suspect) sharing scene text!)
    mm_rows = load_musr_rows("murder_mystery.csv")[16:40]
    sys_mm = "You are a careful detective evidence extractor. Follow instructions strictly."
    mm_groups: List[List[Tuple[List[int], List[int]]]] = []
    for row in mm_rows:
        for sc in chunk_mm_scenes(row["narrative"], target_words=130):
            for sus in row["choices"]:
                if not re.search(rf"\b{re.escape(sus)}\b", sc, flags=re.I):
                    continue
                head = f"Passage:\n{sc}\n\nSuspect: {sus}\n"
                prompts = [
                    (tok.encode(format_chat_prompt(tok, head + f"Is this mainly {sus}'s own claim/alibi? Answer Yes or No.", sys_mm), add_special_tokens=False), yn_ids),
                    (tok.encode(format_chat_prompt(tok, head + f"Evidence on MEANS for {sus}? A) No B) Yes C) Unclear\nOutput ONE letter.", sys_mm), add_special_tokens=False), abc_ids),
                    (tok.encode(format_chat_prompt(tok, head + f"Evidence on MOTIVE for {sus}? A) No B) Yes C) Unclear\nOutput ONE letter.", sys_mm), add_special_tokens=False), abc_ids),
                    (tok.encode(format_chat_prompt(tok, head + f"Evidence on OPPORTUNITY for {sus}? A) No B) Yes C) Unclear\nOutput ONE letter.", sys_mm), add_special_tokens=False), abc_ids),
                ]
                mm_groups.append(prompts)
    out["mm"] = _bench_groups("MM", mm_groups)
    print("  [MM KV]", out["mm"], flush=True)

    # TA (n=24 stories, ALL skill + pair probes share the ENTIRE story prefix!)
    ta_rows = load_musr_rows("team_allocation.csv")[16:40]
    sys_ta = "You are a careful team allocation analyst. Output ONLY A, B, or C."
    ta_groups: List[List[Tuple[List[int], List[int]]]] = []
    for row in ta_rows:
        pcs = [parse_ta_choice(c) for c in row["choices"]]
        people = sorted(pcs[0].keys())
        roles = sorted(set(pcs[0].values()))
        head = f"Story:\n{row['narrative']}\n\n"
        prompts = []
        for p in people:
            for r in roles:
                prompts.append((tok.encode(format_chat_prompt(tok, head + f"How suitable is {p} for '{r}'? A) Poor B) Good C) Unclear", sys_ta), add_special_tokens=False), abc_ids))
        for p1, p2 in combinations(people, 2):
            prompts.append((tok.encode(format_chat_prompt(tok, head + f"How do {p1} and {p2} work together? A) Clash B) Synergy C) Unclear", sys_ta), add_special_tokens=False), abc_ids))
        ta_groups.append(prompts)
    out["ta"] = _bench_groups("TA", ta_groups)
    print("  [TA KV]", out["ta"], flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Coreference + Rolling-Context Rescue on 100% Anonymized 'Styles'
# ---------------------------------------------------------------------------

COREF_RULES: List[Tuple[str, str]] = [
    (r"\b(?:her|his|Mrs\.?\s+Halvorsen's)\s+husband\b", "her husband [Martin Halvorsen]"),
    (r"\bthe\s+(?:big\s+|black-)?bearded\s+man\b", "the bearded man [Martin Halvorsen]"),
    (r"\bMrs\.?\s+Halvorsen's\s+elder\s+stepson\b", "the elder stepson [Arthur Bell]"),
    (r"\bMrs\.?\s+Halvorsen's\s+younger\s+stepson\b", "the younger stepson [Philip Bell]"),
    (r"\bthe\s+(?:old\s+lady's|her)\s+companion\b", "her companion [Beatrice Shaw]"),
    (r"\bthe\s+toxicologist\b", "the toxicologist [Dr. Lindholm]"),
]


def _apply_coref_annotations(text: str) -> str:
    out = text
    for pat, repl in COREF_RULES:
        out = re.sub(pat, repl, out, flags=re.I)
    return out


def _detect_anon(text: str) -> List[str]:
    return [name for name, pats in ANON_CAST.items() if any(re.search(p, text) for p in pats)]


def _extract_novel_chapter_kv(
    model: Any,
    tok: Any,
    cand_map: Dict[str, int],
    ab_shifts: Dict[str, float],
    ci: int,
    scenes: List[str],
    suspects: List[str],
    detect_fn,
    rolling_ctx: str = "",
) -> Tuple[List[SuspectSceneClaim], List[CharacterEdge]]:
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    sys_mm = "You are a careful literary detective assistant. Follow instructions strictly."
    claims: List[SuspectSceneClaim] = []
    edges: List[CharacterEdge] = []

    for si, sc in enumerate(scenes):
        present = [s for s in detect_fn(sc) if s in suspects]
        if not present:
            continue
        ctx_block = f"Prior clues summary: {rolling_ctx}\n\n" if rolling_ctx else ""
        head = f"{ctx_block}Scene:\n{sc}\n\n"
        # Build all probes for all suspects in this scene sharing ONE prefix KV-cache!
        prompt_specs = []
        for sus in present:
            prompt_specs.append((sus, "self", tok.encode(format_chat_prompt(tok, head + f"Question: Is the evidence about {sus} in this passage mainly {sus}'s own spoken claim, excuse, or denial (Yes), rather than objective facts, forensics, the detective's observation, or third-party witnesses (No)?\nAnswer Yes or No:", sys_mm), add_special_tokens=False), yn_ids))
            for attr, q_txt, short_txt in MM_ATTR_SPECS:
                q_suffix = _make_mm_abc_prompt("", sus, q_txt, short_txt)
                prompt_specs.append((sus, attr, tok.encode(format_chat_prompt(tok, head + q_suffix.split("\n\n", 1)[-1], sys_mm), add_special_tokens=False), abc_ids))

        pref, sufs = split_common_prefix([ps[2] for ps in prompt_specs])
        scores: Dict[Tuple[str, str], np.ndarray] = {}
        if len(pref) >= 8 and len(prompt_specs) >= 2:
            cache, plen = prefill_prefix(model, pref)
            for (sus, kind, _, cids), suf in zip(prompt_specs, sufs):
                scores[(sus, kind)] = score_suffix_cached(model, cache, plen, suf, cids)
        else:
            for sus, kind, ids, cids in prompt_specs:
                scores[(sus, kind)] = score_full_unshared(model, ids, cids)

        for sus in present:
            p_self = float(_softmax_np(scores[(sus, "self")])[1])
            triples = {}
            for attr in ("means", "motive", "opp"):
                lg = scores[(sus, attr)].copy()
                sh = float(ab_shifts.get(attr, 0.0))
                ps = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
                # _make_mm_abc_prompt: A=SUPPORTS(T), B=CONTRADICTS(F), C=NEITHER(U) -> (p_F, p_T, p_U)
                triples[attr] = (float(ps[1]), float(ps[0]), float(ps[2]))
            claims.append(SuspectSceneClaim(
                scene_idx=ci * 100 + si,
                suspect=sus,
                speaker_is_self=round(p_self, 4),
                p_means=triples["means"],
                p_motive=triples["motive"],
                p_opp=triples["opp"],
                quote=sc[:160],
            ))
    return claims, edges


def _eval_novel_series(suspects: List[str], gt: str, ch_claims: Dict[int, List[SuspectSceneClaim]]) -> Dict[str, Any]:
    chs = sorted(ch_claims.keys())
    half = chs[len(chs) // 2:]
    all_cl: List[SuspectSceneClaim] = []
    sb_ranks, nr_ranks, nl_ranks, mf_ranks, hs_ranks = [], [], [], [], []
    unsat = 0
    for ci in chs:
        all_cl.extend(ch_claims[ci])
        r_sb = solve_conspiracy_whodunit(suspects, all_cl, [])
        r_nr = solve_conspiracy_whodunit(suspects, all_cl, [], recency_gamma=1.0)
        r_nl = solve_conspiracy_whodunit(suspects, all_cl, [], lam_lie_per_claim=1e6)
        ph, st = hard_sat_whodunit(suspects, all_cl)
        if st == "unsat":
            unsat += 1
        cnt = {s: sum(1 for c in all_cl if c.suspect == s) for s in suspects}
        mf_ord = sorted(suspects, key=lambda s: (-cnt[s], s))
        f_cnt = {s: sum(1 for c in all_cl if c.suspect == s for tri in (c.p_means, c.p_motive, c.p_opp) if tri[0] >= tri[1] and tri[0] >= tri[2]) for s in suspects}
        hs_ord = sorted(suspects, key=lambda s: (f_cnt[s], s))
        sb_ranks.append([x["suspect"] for x in r_sb["single_ranking"]].index(gt) + 1)
        nr_ranks.append([x["suspect"] for x in r_nr["single_ranking"]].index(gt) + 1)
        nl_ranks.append([x["suspect"] for x in r_nl["single_ranking"]].index(gt) + 1)
        mf_ranks.append(mf_ord.index(gt) + 1)
        hs_ranks.append(hs_ord.index(gt) + 1)

    h_idx = len(chs) // 2
    def _m(rs): return {"final_rank": int(rs[-1]), "mrr_all": round(float(np.mean([1.0/r for r in rs])), 4), "mrr_second_half": round(float(np.mean([1.0/r for r in rs[h_idx:]])), 4)}
    return {
        "softbus": _m(sb_ranks),
        "no_recency": _m(nr_ranks),
        "no_lie": _m(nl_ranks),
        "mention_freq": _m(mf_ranks),
        "hard_sat": _m(hs_ranks),
        "hard_sat_unsat_chapters": int(unsat),
        "n_chapters": len(chs),
        "n_claims": len(all_cl),
        "gt_rank_curve": sb_ranks,
    }


def run_styles_anon_coref_rescue(model, tok, cand_map, ab_shifts) -> Dict[str, Any]:
    print("\n=== 2. Coref + Rolling-Context Rescue on 100% Anonymized 'Styles' ===", flush=True)
    raw = NOVEL_PATH.read_text(encoding="utf-8", errors="replace")
    chapters = [(ci, anonymize_text(t), _apply_coref_annotations(anonymize_text(b))) for ci, t, b in parse_chapters(raw)]
    full_txt = "\n".join(b for _, _, b in chapters)
    leaks = {w: len(re.findall(rf"\b{re.escape(w)}\b", full_txt, flags=re.I)) for w in FORBIDDEN_ORIGINALS}
    assert all(v == 0 for v in leaks.values()), f"Leaks found: {leaks}"

    ch_claims: Dict[int, List[SuspectSceneClaim]] = {}
    rolling_ctx = ""
    t0 = time.perf_counter()
    for ci, _, body in chapters:
        scenes = chunk_chapter_scenes(body, target_words=400)
        cls, _ = _extract_novel_chapter_kv(model, tok, cand_map, ab_shifts, ci, scenes, ANON_SUSPECTS, _detect_anon, rolling_ctx)
        ch_claims[ci] = cls
        # Build 2-sentence rolling factual summary from top objective clues so far
        all_obj = [c for ch_l in ch_claims.values() for c in ch_l if c.speaker_is_self < 0.5]
        if all_obj:
            top_c = sorted(all_obj, key=lambda c: c.p_means[1] + c.p_motive[1] + c.p_opp[1], reverse=True)[:2]
            rolling_ctx = " ".join(f"{c.suspect} had strong clues (M={c.p_means[1]:.2f}, V={c.p_motive[1]:.2f}, O={c.p_opp[1]:.2f})." for c in top_c)
        print(f"  [Styles-Anon+Coref ch {ci:02d}/13] {len(cls)} claims ({time.perf_counter()-t0:.1f}s)", flush=True)

    res = _eval_novel_series(ANON_SUSPECTS, ANON_GT, ch_claims)
    res["residual_leaks"] = leaks
    res["compile_seconds"] = round(time.perf_counter() - t0, 1)
    # Culprit mean Means comparison
    gt_means = [c.p_means[1] for cl in ch_claims.values() for c in cl if c.suspect == ANON_GT]
    res["culprit_mean_p_means"] = round(float(np.mean(gt_means)), 4) if gt_means else 0.0
    print("  -> Styles-Anon+Coref:", res["softbus"], "culprit_means=", res["culprit_mean_p_means"], flush=True)
    return res


# ---------------------------------------------------------------------------
# 3. CleanWhodunit-8x12: 100% Contamination-Free Multi-Chapter Detective Suite
# ---------------------------------------------------------------------------

NAME_POOLS = [
    ["Kieran Okafor", "Tessa Lind", "Devon Takahashi", "Nadia Kowalski", "Graham Patel", "Sonia Alvarez"],
    ["Henrik Solberg", "Maya Subramanian", "Owen Gallagher", "Priya Deshmukh", "Lucas Moreau", "Camille Sato"],
    ["Tomasz Nowak", "Keiko Watanabe", "Farah Haddad", "Caleb Mensah", "Irene Petrov", "Mateo Delgado"],
    ["Bram Jansen", "Amina Yusuf", "Rohan Kulkarni", "Sylvie Laurent", "Declan Byrne", "Yuki Fujimoto"],
    ["Darius Ndiaye", "Freya Holm", "Anand Rao", "Beatriz Costa", "Jonas Berg", "Leila Mansour"],
    ["Rafael Silva", "Sora Nakamura", "Talia Ben-Ari", "Kwame Boateng", "Maren Dahl", "Viktor Novak"],
    ["Nikhil Verma", "Astrid Nygaard", "Samira Haddad", "Gideon Park", "Elena Rossi", "Trevor Osei"],
    ["Tariq Al-Jamil", "Linnea Ek", "Kofi Mensah", "Clara Hofmann", "Arjun Mehta", "Mei-Ling Zhou"],
]

WEAPONS = ["sodium azide vial", "insulin syringe", "cyanide capsule", "digitalis tincture", "carbon monoxide valve", "arsenic tonic", "chloroform rag", "potassium solution"]
SETTINGS = ["coastal lighthouse", "alpine observatory", "glasshouse conservatory", "harbor archive", "mountain lodge", "botanical estate", "riverfront manor", "railway hotel"]


def generate_clean_whodunit_dataset() -> List[Dict[str, Any]]:
    """Generate 8 brand-new, zero-contamination 12-chapter detective mysteries."""
    rng = np.random.default_rng(20261225)
    books = []
    for bi in range(8):
        suspects = NAME_POOLS[bi]
        culprit = suspects[int(rng.integers(0, len(suspects)))]
        # Pick 2 high-mention red herrings (different from culprit)
        others = [s for s in suspects if s != culprit]
        rng.shuffle(others)
        rh1, rh2 = others[0], others[1]
        inns = others[2:]
        weapon = WEAPONS[bi]
        setting = SETTINGS[bi]
        victim = f"Director {['Halden', 'Kerr', 'Morton', 'Sable', 'Baird', 'Vance', 'Orlov', 'Lowe'][bi]}"

        chapters = []
        for ch in range(1, 13):
            scenes = []
            # Red herring appears often in early/mid chapters but is EXONERATED on at least 1 attribute
            scenes.append(
                f"During chapter {ch} at the {setting}, Detective Lin reviewed notes about {rh1}. "
                f"Though {rh1} argued loudly with {victim} last month, verified security logs and lab tests confirm "
                f"{rh1} had no access to the {weapon} and was visibly absent at the time of death."
            )
            scenes.append(
                f"In a tense interview at the {setting}, {rh2} expressed anger about the restructuring, "
                f"yet two independent clerks verified {rh2} never handled the {weapon} and remained in the north wing all evening."
            )
            # Innocent bystanders get clear exoneration clues
            inn = inns[(ch - 1) % len(inns)]
            scenes.append(
                f"Investigators checked {inn}'s movements during chapter {ch}. "
                f"Witnesses confirmed {inn} had no quarrel with {victim}, no technical means to prepare the {weapon}, "
                f"and signed the main gate register far from the crime scene."
            )
            # Culprit fabricates self-alibis in chapters 2..8 (tests r_{s,t}!)
            if ch in (2, 4, 6, 8):
                scenes.append(
                    f"\"I swear on my honor,\" {culprit} insisted to Detective Lin, \"I was fast asleep in my quarters "
                    f"and nowhere near the {setting} corridor when {victim} collapsed. I could never have touched any {weapon}.\""
                )
            # Objective forensic evidence converges across chapters 5..12 (tests temporal recency & reliability!)
            if ch in (5, 7, 9, 10, 11, 12):
                m_txt = f"forensic residue on {culprit}'s cuff matched the {weapon}" if ch >= 7 else f"a purchase receipt in {culprit}'s desk matched ingredients for the {weapon}"
                v_txt = f"an audit discovered {victim} was about to expose {culprit}'s embezzlement scheme"
                o_txt = f"keycard telemetry proved {culprit} entered the {victim}'s study alone two minutes before the collapse" if ch >= 9 else f"a night watchman saw {culprit}'s silhouette near the study door during the critical window"
                scenes.append(
                    f"New independent forensic records surfaced in chapter {ch}. Laboratory analysis showed {m_txt}. "
                    f"Financial files revealed {v_txt}. Finally, {o_txt}."
                )
            chapters.append({"chapter_idx": ch, "title": f"Chapter {ch}", "scenes": scenes})

        books.append({
            "book_id": f"clean_{bi+1:02d}",
            "setting": setting,
            "weapon": weapon,
            "victim": victim,
            "suspects": suspects,
            "culprit": culprit,
            "red_herrings": [rh1, rh2],
            "chapters": chapters,
        })
    CLEAN_DATA_JSON.write_text(json.dumps(books, indent=2))
    print(f"Generated {len(books)} contamination-free 12-ch novels -> {CLEAN_DATA_JSON}")
    return books


def run_clean_whodunit_eval(model, tok, cand_map, ab_shifts) -> Dict[str, Any]:
    print("\n=== 3. CleanWhodunit-8x12 Zero-Contamination Benchmark ===", flush=True)
    books = generate_clean_whodunit_dataset()
    per_book = []
    t_all = time.perf_counter()

    for b in books:
        suspects = b["suspects"]
        detect_fn = lambda txt, sus=suspects: [s for s in sus if s in txt]
        ch_claims: Dict[int, List[SuspectSceneClaim]] = {}
        t0 = time.perf_counter()
        raw_bytes = 0
        for ch in b["chapters"]:
            cls, _ = _extract_novel_chapter_kv(model, tok, cand_map, ab_shifts, ch["chapter_idx"], ch["scenes"], suspects, detect_fn)
            ch_claims[ch["chapter_idx"]] = cls
            raw_bytes += len(json.dumps([c.to_dict() for c in cls]).encode("utf-8"))
        ev = _eval_novel_series(suspects, b["culprit"], ch_claims)
        ev["book_id"] = b["book_id"]
        ev["culprit"] = b["culprit"]
        ev["cartridge_kb"] = round(raw_bytes / 1024.0, 2)
        ev["compile_s"] = round(time.perf_counter() - t0, 1)
        per_book.append(ev)
        print(f"  [{b['book_id']}] SoftBus=#{ev['softbus']['final_rank']} (MRR2={ev['softbus']['mrr_second_half']:.3f}) | Mention=#{ev['mention_freq']['final_rank']} | HardSAT=#{ev['hard_sat']['final_rank']} (UNSAT={ev['hard_sat_unsat_chapters']}/12) | {ev['cartridge_kb']} KB ({ev['compile_s']}s)", flush=True)

    def _agg(mkey: str) -> Dict[str, float]:
        return {
            "top1_acc": round(float(np.mean([1.0 if b[mkey]["final_rank"] == 1 else 0.0 for b in per_book])), 4),
            "mean_mrr_all": round(float(np.mean([b[mkey]["mrr_all"] for b in per_book])), 4),
            "mean_mrr_second_half": round(float(np.mean([b[mkey]["mrr_second_half"] for b in per_book])), 4),
            "mean_final_rank": round(float(np.mean([b[mkey]["final_rank"] for b in per_book])), 2),
        }

    summary = {
        "n_books": len(per_book),
        "n_chapters_per_book": 12,
        "n_suspects_per_book": 6,
        "mean_cartridge_kb": round(float(np.mean([b["cartridge_kb"] for b in per_book])), 2),
        "total_compile_seconds": round(time.perf_counter() - t_all, 1),
        "methods": {k: _agg(k) for k in ("softbus", "no_recency", "no_lie", "mention_freq", "hard_sat")},
        "mean_hard_sat_unsat_rate": round(float(np.mean([b["hard_sat_unsat_chapters"] / 12.0 for b in per_book])), 4),
        "per_book": per_book,
    }
    print("  -> CleanWhodunit-8x12 summary:", summary["methods"], flush=True)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading frozen Qwen3-1.7B ONCE from {QWEN17B}...", flush=True)
    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
    ab_shifts = compute_null_ab_shifts(model, tok, cand_map)

    out: Dict[str, Any] = {"ab_shifts": ab_shifts}
    out["prefix_kv_benchmark"] = run_prefix_kv_benchmark(model, tok, cand_map)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    out["styles_anon_coref_rescue"] = run_styles_anon_coref_rescue(model, tok, cand_map, ab_shifts)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    out["clean_whodunit_8x12"] = run_clean_whodunit_eval(model, tok, cand_map, ab_shifts)
    out["total_seconds"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2))

    del model, tok
    mx.clear_cache()
    gc.collect()
    print(f"\nDONE ALL in {out['total_seconds']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
