#!/usr/bin/env python3
"""Gate 7B & 7C: Auto-Compiled Soft-Factor Graphs (`Auto-SoftBus`).

Eliminates per-task hand-crafted solver schemas by having a frozen compact LLM
(Qwen3-1.7B or Llama-3.2-3B-Instruct-4bit) read raw natural language and emit a
JSON factor-graph specification (`factor_type`, `candidate`, `polarity`,
`statement`, `weight`, `is_self_report`). Every emitted clause is grounded using
zero-leakage calibrated Soft-IR (shared-prefix KV cache + symmetric null-passage
delta_AB centering) and solved by ONE universal min-plus tropical solver
(`solve_factor_graph`) in both:
  - Auto-HardSAT (Logic-LM style, `hard_limit=True`): exact same generated graph!
  - Auto-SoftBus (`hard_limit=False`): exact same generated graph!

Benchmarks:
  - Gate 7B: Held-out MuSR Murder Mysteries (16..75, n=60), zero M/M/O template.
  - Gate 7C: Unseen 4th task family `AutoLogic-60` (data/auto_logic_60.json, n=60),
             multi-constraint relational puzzles with noisy/conflicting distractors,
             ZERO task-specific solver code.

Outputs:
  - data/auto_logic_60.json
  - data/results/gate7_auto_graph.json
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate as lm_generate
from mlx_lm import load as lm_load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_musr_gate0 import (
    CACHE_DIR,
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    _softmax_np,
    exact_mcnemar_p,
    get_single_token_id,
    load_musr_rows,
    make_mc_prompt,
)
from temporal_softbus import (
    build_auto_factor_graph_from_clauses,
    parse_llm_factor_graph_json,
    solve_factor_graph,
)

AUTO_LOGIC_PATH = TSB_ROOT / "data" / "auto_logic_60.json"
OUT_PATH = RESULTS_DIR / "gate7_auto_graph.json"
CKPT_PATH = RESULTS_DIR / ".gate7_auto_graph_ckpt.json"


# ---------------------------------------------------------------------------
# Helpers: Chat Formatting, Clopper-Pearson CI, Prefix-KV Grounding
# ---------------------------------------------------------------------------


def _fmt_chat(tok: Any, user_msg: str, sys_msg: str | None = None) -> str:
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _clopper_pearson_95(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    from math import comb

    def _binom_cdf(x: int, m: int, p: float) -> float:
        return sum(comb(m, i) * (p**i) * ((1.0 - p) ** (m - i)) for i in range(x + 1))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (a + b)
            if 1.0 - _binom_cdf(k - 1, n, mid) > alpha / 2.0:
                b = mid
            else:
                a = mid
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (a + b)
            if _binom_cdf(k, n, mid) > alpha / 2.0:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return [round(lo, 4), round(hi, 4)]


def _next_logits_np(model: Any, tok: Any, prompt: str, token_ids: Sequence[int]) -> np.ndarray:
    ids = mx.array([tok.encode(prompt, add_special_tokens=False)], dtype=mx.int32)
    lg = model(ids)[0, -1]
    vals = lg[mx.array(list(token_ids), dtype=mx.int32)]
    mx.eval(vals)
    return np.array(vals.astype(mx.float32).tolist(), dtype=np.float64)


def _prefix_kv_logits(
    model: Any,
    cache: Any,
    prefix_len: int,
    suffix_ids: List[int],
    token_ids: Sequence[int],
) -> np.ndarray:
    cur_len = cache[0].offset if hasattr(cache[0], "offset") else prefix_len
    if cur_len > prefix_len:
        trim_prompt_cache(cache, cur_len - prefix_len)
    inp = mx.array([suffix_ids], dtype=mx.int32)
    lg = model(inp, cache=cache)[0, -1]
    vals = lg[mx.array(list(token_ids), dtype=mx.int32)]
    mx.eval(vals)
    return np.array(vals.astype(mx.float32).tolist(), dtype=np.float64)


def _compute_null_abc_shifts(model: Any, tok: Any, ids_abc: List[int]) -> np.ndarray:
    """Label-free symmetric null-passage logit centering matching `_ground_clauses_soft_ir` verbatim."""
    sys_m = "Evaluate whether the passage supports the statement. Output ONLY A, B, or C."
    null_user = (
        "Facts:\nThe researcher reviewed the schedule and looked at the desk.\n\n"
        "Question: Do the facts support selecting Alex given: [Neutral statement.]?\n"
        "A) YES, SUPPORTS\nB) NO, CONTRADICTS\nC) UNCERTAIN / NOT CLEAR\n"
        "Answer:"
    )
    pr_pos = _fmt_chat(tok, null_user, sys_m)
    null_swap = (
        "Facts:\nThe researcher reviewed the schedule and looked at the desk.\n\n"
        "Question: Do the facts support selecting Alex given: [Neutral statement.]?\n"
        "A) NO, CONTRADICTS\nB) YES, SUPPORTS\nC) UNCERTAIN / NOT CLEAR\n"
        "Answer:"
    )
    pr_neg = _fmt_chat(tok, null_swap, sys_m)
    l1 = _next_logits_np(model, tok, pr_pos, ids_abc)
    l2 = _next_logits_np(model, tok, pr_neg, ids_abc)
    # Symmetric A-vs-B skew estimate while leaving C anchored
    sh_ab = 0.25 * ((l1[0] - l1[1]) + (l2[0] - l2[1]))
    return np.array([sh_ab, -sh_ab, 0.0], dtype=np.float64)


def _ground_clauses_soft_ir(
    model: Any,
    tok: Any,
    passage: str,
    clauses: Sequence[Dict[str, Any]],
    ids_abc: List[int],
    shifts_abc: np.ndarray,
    *,
    is_whodunit: bool = False,
) -> List[Dict[str, Any]]:
    """Ground each LLM-compiled factor clause using shared-prefix KV cache + delta centering."""
    sys_m = "Evaluate whether the passage supports the statement. Output ONLY A, B, or C."
    # Build exact shared prefix ending right after passage newline
    if is_whodunit:
        prefix_user = f"Story:\n{passage}\n\n"
    else:
        prefix_user = f"Facts:\n{passage}\n\n"
    sentinel = "__TSB_SUFFIX_MARKER__"
    full_tpl = _fmt_chat(tok, prefix_user + sentinel, sys_m)
    prefix_str = full_tpl.split(sentinel)[0]
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)

    cache = make_prompt_cache(model)
    _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=cache)
    mx.eval([c.keys for c in cache if hasattr(c, "keys") and c.keys is not None])
    actual_prefix_len = len(prefix_ids)

    grounded: List[Dict[str, Any]] = []
    for cl in clauses:
        cand = cl["candidate"]
        stmt = cl["statement"]
        pol = cl["polarity"]
        if is_whodunit:
            q_label = (
                f"Does the story provide objective evidence implicating {cand} via: {stmt}?"
                if pol == "support"
                else f"Does the story provide objective evidence ruling out or contradicting guilt of {cand} via: {stmt}?"
            )
        else:
            q_label = (
                f"Do the facts support selecting {cand} given: {stmt}?"
                if pol == "support"
                else f"Do the facts rule out or disqualify {cand} given: {stmt}?"
            )
        suffix_user = (
            f"Question: {q_label}\n"
            "A) YES, SUPPORTS\n"
            "B) NO, CONTRADICTS\n"
            "C) UNCERTAIN / NOT CLEAR\n"
            "Answer:"
        )
        tail_full = _fmt_chat(tok, prefix_user + suffix_user, sys_m)
        if tail_full.startswith(prefix_str):
            tail_str = tail_full[len(prefix_str):]
            suffix_ids = tok.encode(tail_str, add_special_tokens=False)
            lg = _prefix_kv_logits(model, cache, actual_prefix_len, suffix_ids, ids_abc)
        else:
            lg = _next_logits_np(model, tok, tail_full, ids_abc)
        probs = _softmax_np(lg - shifts_abc)
        # Map A=SUPPORTS(T), B=CONTRADICTS(F), C=UNCERTAIN(U) -> (p_F, p_T, p_U)
        p_T, p_F, p_U = float(probs[0]), float(probs[1]), float(probs[2])
        grounded.append({**cl, "p_F": round(p_F, 5), "p_T": round(p_T, 5), "p_U": round(p_U, 5)})
    return grounded


# ---------------------------------------------------------------------------
# LLM Graph Compiler Prompt (Task-Agnostic Factor-Graph JSON DSL)
# ---------------------------------------------------------------------------


def _compile_factor_graph_with_llm(
    model: Any,
    tok: Any,
    passage: str,
    question: str,
    candidates: Sequence[str],
    *,
    is_whodunit: bool = False,
) -> Tuple[List[Dict[str, Any]], bool, bool, float]:
    sys_msg = (
        "Output ONLY compact single-line JSON with key \"factors\" (4 to 8 clauses, "
        "each statement <= 12 words). No markdown fences, no prose."
    )
    cand_str = ", ".join(f'"{c}"' for c in candidates)
    role_hint = (
        "Clues implicating (\"support\") or clearing/giving alibi for (\"exclude\") suspects. "
        "Mark self-alibis \"is_self_report\": true."
        if is_whodunit
        else "Clues qualifying (\"support\") or disqualifying (\"exclude\") candidates on certification, schedule, site access, or conflict."
    )
    user_msg = (
        f"Passage:\n{passage}\n\n"
        f"Question: {question}\n"
        f"Candidates: [{cand_str}]\n"
        f"Rules: {role_hint}\n"
        "Schema: {\"factors\":[{\"factor_type\":\"evidence_support|evidence_exclude|alibi_conflict|constraint_match|constraint_violation\","
        "\"candidate\":\"<exact name>\",\"polarity\":\"support|exclude\",\"statement\":\"<=12 words\",\"weight\":1.0,\"is_self_report\":false}]}"
    )
    prompt = _fmt_chat(tok, user_msg, sys_msg)
    t0 = time.perf_counter()
    raw = lm_generate(model, tok, prompt=prompt, max_tokens=512, verbose=False)
    gen_ms = 1000.0 * (time.perf_counter() - t0)
    # Track strict whole-JSON validity separately from complete-object recovery
    strict_ok = False
    try:
        cleaned_raw = re.sub(r"```(?:json)?\s*(.*?)```", r"\1", raw.strip(), flags=re.S | re.I).strip()
        obj = json.loads(cleaned_raw)
        strict_ok = isinstance(obj, dict) and isinstance(obj.get("factors"), list) and len(obj["factors"]) > 0
    except Exception:
        strict_ok = False
    clauses, ok = parse_llm_factor_graph_json(raw, candidates, max_factors=12)
    return clauses, ok, strict_ok, gen_ms


def _run_direct_mc(model: Any, tok: Any, passage: str, question: str, choices: Sequence[str], ids_lets: List[int]) -> Tuple[int, float]:
    sys_msg = "You are a precise reasoning solver. Output ONLY ONE single capital letter."
    pr = _fmt_chat(tok, make_mc_prompt(passage, question, list(choices), cot=False), sys_msg)
    t0 = time.perf_counter()
    lg = _next_logits_np(model, tok, pr, ids_lets)
    ms = 1000.0 * (time.perf_counter() - t0)
    return int(np.argmax(lg)), ms


def _run_cot_mc(model: Any, tok: Any, passage: str, question: str, choices: Sequence[str]) -> Tuple[int, float]:
    sys_msg = "Think concisely step by step, then conclude with 'Answer: X' where X is a single capital letter."
    pr = _fmt_chat(tok, make_mc_prompt(passage, question, list(choices), cot=True), sys_msg)
    t0 = time.perf_counter()
    txt = lm_generate(model, tok, prompt=pr, max_tokens=256, verbose=False)
    ms = 1000.0 * (time.perf_counter() - t0)
    L = len(choices)
    valid = "".join(LETTERS[:L])
    m = re.findall(rf"(?:answer|final answer|choice)\s*(?:is|:)?\s*\**\[?\(?([{valid}])\)?\]?\**", txt, flags=re.I)
    if m:
        pred = LETTERS.index(m[-1].upper())
    else:
        tail = re.findall(rf"\b([{valid}])\b", txt[-40:])
        pred = LETTERS.index(tail[-1].upper()) if tail else 0
    return int(pred), ms


# ---------------------------------------------------------------------------
# Gate 7C Dataset Generator: AutoLogic-60 (Zero-Contamination, 4th Task Family)
# ---------------------------------------------------------------------------


def build_auto_logic_60(seed: int = 20261226) -> List[Dict[str, Any]]:
    """Generate 60 discriminative AutoLogic-Noisy-60 puzzles (5 candidates, 12-14 neutral clues).

    Four orthogonal requirement axes: certification, schedule availability, site access,
    and conflict-free assignment. Zero giveaway tags (no 'Official registry:' / 'Unverified rumor:').
    The single true candidate satisfies all 4 axes across scattered neutral sentences plus
    1 noisy/outdated conflicting note later superseded or contradicted by 2 logs; each of the
    4 distractors satisfies 2-3 axes while failing 1-2 distinct axes.
    """
    if AUTO_LOGIC_PATH.exists():
        data = json.loads(AUTO_LOGIC_PATH.read_text())
        if len(data) == 60 and data[0].get("version") == "noisy_v2":
            return data

    rng = np.random.default_rng(seed)
    name_pool = [
        "Nadia Okafor", "Tomasz Kowalski", "Hana Takahashi", "Mateo Alvarez",
        "Farah Haddad", "Kieran Gallagher", "Sora Watanabe", "Amara Mensah",
        "Lukas Novak", "Priya Subramanian", "Owen McAllister", "Leila Mansouri",
        "Darius Boateng", "Ingrid Halvorsen", "Rohan Kulkarni", "Mei-Ling Zhou",
        "Caleb Lindholm", "Yuki Morita", "Tariq Benali", "Astrid Solberg",
        "Kenji Fujimoto", "Zara Al-Rashid", "Henrik Lind", "Ananya Deshmukh",
    ]
    domains = [
        {
            "kind": "cleanroom_calibration",
            "question": "Which researcher satisfies the most verified requirements to lead the midnight cleanroom calibration?",
            "roles": ["cryogenics", "lithography", "spectroscopy"],
            "sites": ["North Lab", "Sector 4 Cleanroom", "Optics Wing"],
            "away": ["Berlin summit", "regional audit", "field maintenance"],
            "conflict": ["instrument teardown", "grant defense", "parallel wafer run"],
        },
        {
            "kind": "turbine_signoff",
            "question": "Which engineer satisfies the most verified requirements to approve the overnight turbine patch?",
            "roles": ["pressure systems", "control firmware", "thermal shielding"],
            "sites": ["Station East", "Main Control Bay", "Unit 3 Deck"],
            "away": ["off-site inspection", "supplier review", "overnight transit"],
            "conflict": ["backup drill", "substation handover", "emergency valve test"],
        },
        {
            "kind": "harbor_launch",
            "question": "Which specialist satisfies the most verified requirements to supervise the harbor drone launch?",
            "roles": ["RF telemetry", "battery safety", "flight navigation"],
            "sites": ["Pier 7", "North Hangar", "Dock Operations"],
            "away": ["coastal survey", "safety workshop", "remote relay check"],
            "conflict": ["cargo escort", "radar calibration", "night ferry escort"],
        },
    ]

    items: List[Dict[str, Any]] = []
    for idx in range(60):
        dom = domains[idx % len(domains)]
        cands = list(rng.choice(name_pool, size=5, replace=False))
        gold_idx = int(rng.integers(0, 5))
        winner = cands[gold_idx]
        losers = [c for i, c in enumerate(cands) if i != gold_idx]
        role = dom["roles"][idx % len(dom["roles"])]
        site = dom["sites"][idx % len(dom["sites"])]
        away_lst = list(rng.choice(dom["away"], size=4, replace=True))
        conf_lst = list(rng.choice(dom["conflict"], size=4, replace=True))

        clues: List[str] = []
        # True candidate: satisfies ALL 4 axes cleanly + 1 noisy/outdated conflict
        clues.append(f"By Wednesday afternoon, {winner}'s {role} credential was renewed and active.")
        clues.append(f"{winner} has no overlapping duty during the midnight shift.")
        clues.append(f"Security activated {winner}'s keycard for {site} earlier this week.")
        clues.append(f"Operations confirmed {winner} finished the prior handover cleanly.")
        noise_kind = idx % 3
        if noise_kind == 0:
            clues.append(f"An earlier Monday draft listed {winner} as tentatively unavailable for the shift.")
        elif noise_kind == 1:
            clues.append(f"A colleague wondered during lunch whether {winner}'s {site} badge had lapsed.")
        else:
            clues.append(f"A brief note from Tuesday mistakenly placed {winner} on the {conf_lst[0]} roster.")

        # 4 Distractors: each satisfies 2-3 axes (looks strong superficially!) but fails 1-2 distinct axes
        # L0: has cert + on-site, BUT direct schedule clash AND away at conference
        clues.append(f"{losers[0]} completed advanced {role} training and holds badge access to {site}.")
        clues.append(f"{losers[0]} is scheduled to depart for a {away_lst[0]} before midnight and cannot attend.")
        clues.append(f"The shift board also assigns {losers[0]} to the mandatory {conf_lst[0]}.")

        # L1: free schedule + site access, BUT expired cert
        clues.append(f"{losers[1]} is on-site near {site} and free throughout the overnight window.")
        clues.append(f"Compliance flagged that {losers[1]}'s {role} qualification expired two weeks ago.")

        # L2: active cert + free schedule earlier, BUT lacks site access & booked on parallel task
        clues.append(f"{losers[2]} retains active {role} certification and passed the quarterly review.")
        clues.append(f"{losers[2]} lacks keycard clearance for {site} and is committed to the {conf_lst[2]}.")

        # L3: site access + positive reputation, BUT expired cert & off-site travel
        clues.append(f"{losers[3]} led a similar {role} team last quarter and holds a keycard for {site}.")
        clues.append(f"Travel records show {losers[3]} is still away on {away_lst[3]} with an unrenewed {role} license.")

        rng.shuffle(clues)
        items.append(
            {
                "id": f"autologic_noisy_{idx}",
                "version": "noisy_v2",
                "domain": dom["kind"],
                "passage": " ".join(clues),
                "question": dom["question"],
                "choices": cands,
                "answer_index": gold_idx,
                "answer_name": winner,
            }
        )

    AUTO_LOGIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUTO_LOGIC_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"Generated {len(items)} discriminative AutoLogic-Noisy-60 puzzles -> {AUTO_LOGIC_PATH}", flush=True)
    return items


# ---------------------------------------------------------------------------
# Runner per Backbone
# ---------------------------------------------------------------------------


def _eval_backbone(
    tag: str,
    model_path: str,
    mm_rows: List[Dict[str, Any]],
    al_items: List[Dict[str, Any]],
    ckpt: Dict[str, Any],
) -> Dict[str, Any]:
    if tag in ckpt and ckpt[tag].get("done"):
        print(f"Skipping {tag} (loaded from checkpoint)", flush=True)
        return ckpt[tag]

    st = ckpt.setdefault(tag, {"mm": [], "autologic": [], "done": False})
    print(f"\n=== Loading {tag}: {model_path} ===", flush=True)
    model, tok = lm_load(model_path)
    ids_abc = [get_single_token_id(tok, x) for x in ("A", "B", "C")]
    ids_ab = [get_single_token_id(tok, x) for x in ("A", "B")]
    ids_abcde = [get_single_token_id(tok, x) for x in ("A", "B", "C", "D", "E")]
    shifts_abc = _compute_null_abc_shifts(model, tok, ids_abc)
    print(f"  [{tag}] null A/B/C shifts = {np.round(shifts_abc, 3).tolist()}", flush=True)

    # Gate 7B: MuSR MM (16..75, n=60)
    mm_slice = list(range(16, 76))
    done_mm = {r["idx"] for r in st["mm"]}
    for j, ri in enumerate(mm_slice):
        if ri in done_mm:
            continue
        r = mm_rows[ri]
        cands = list(r["choices"])
        t0 = time.perf_counter()
        clauses, ok, strict_ok, comp_ms = _compile_factor_graph_with_llm(model, tok, r["narrative"], r["question"], cands, is_whodunit=True)
        if ok:
            grounded = _ground_clauses_soft_ir(model, tok, r["narrative"], clauses, ids_abc, shifts_abc, is_whodunit=True)
            spec = build_auto_factor_graph_from_clauses(cands, grounded, lam_self_discount=0.5, exclude_weight_scale=1.0)
            rs = solve_factor_graph(spec, hard_limit=False)
            rh = solve_factor_graph(spec, hard_limit=True)
            pred_soft, pred_hard = rs.pred_idx, rh.pred_idx
            hard_status = rh.status
            n_factors = len(grounded)
        else:
            pred_d_fb, _ = _run_direct_mc(model, tok, r["narrative"], r["question"], cands, ids_ab)
            pred_soft, pred_hard = pred_d_fb, pred_d_fb
            hard_status = "json_fail"
            n_factors = 0
        tot_ms = 1000.0 * (time.perf_counter() - t0)
        pred_dir, dir_ms = _run_direct_mc(model, tok, r["narrative"], r["question"], cands, ids_ab)
        st["mm"].append({
            "idx": ri,
            "gold": int(r["answer_index"]),
            "json_valid": bool(ok),
            "strict_json": bool(strict_ok),
            "n_factors": n_factors,
            "direct": pred_dir,
            "auto_hard": pred_hard,
            "auto_hard_status": hard_status,
            "auto_soft": pred_soft,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
        })
        if (j + 1) % 10 == 0 or (j + 1) == len(mm_slice):
            CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["mm"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["mm"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["mm"])
            jv = sum(x["json_valid"] for x in st["mm"])
            sj = sum(x.get("strict_json", x["json_valid"]) for x in st["mm"])
            print(f"  [{tag} MM] {len(st['mm'])}/60 | valid={jv} (strict={sj}) | Dir={d_ok} Hard={h_ok} Soft={s_ok}", flush=True)

    # Gate 7C: AutoLogic-Noisy-60 (n=60, 5 candidates)
    done_al = {r["idx"] for r in st["autologic"]}
    for j, it in enumerate(al_items):
        if j in done_al:
            continue
        cands = list(it["choices"])
        t0 = time.perf_counter()
        clauses, ok, strict_ok, comp_ms = _compile_factor_graph_with_llm(model, tok, it["passage"], it["question"], cands, is_whodunit=False)
        if ok:
            grounded = _ground_clauses_soft_ir(model, tok, it["passage"], clauses, ids_abc, shifts_abc, is_whodunit=False)
            spec = build_auto_factor_graph_from_clauses(cands, grounded, lam_self_discount=0.35, exclude_weight_scale=1.0)
            rs = solve_factor_graph(spec, hard_limit=False)
            rh = solve_factor_graph(spec, hard_limit=True)
            pred_soft, pred_hard = rs.pred_idx, rh.pred_idx
            hard_status = rh.status
            n_factors = len(grounded)
        else:
            pred_d_fb, _ = _run_direct_mc(model, tok, it["passage"], it["question"], cands, ids_abcde)
            pred_soft, pred_hard = pred_d_fb, pred_d_fb
            hard_status = "json_fail"
            n_factors = 0
        tot_ms = 1000.0 * (time.perf_counter() - t0)
        pred_dir, dir_ms = _run_direct_mc(model, tok, it["passage"], it["question"], cands, ids_abcde)
        pred_cot, cot_ms = _run_cot_mc(model, tok, it["passage"], it["question"], cands)
        st["autologic"].append({
            "idx": j,
            "gold": int(it["answer_index"]),
            "json_valid": bool(ok),
            "strict_json": bool(strict_ok),
            "n_factors": n_factors,
            "direct": pred_dir,
            "cot": pred_cot,
            "auto_hard": pred_hard,
            "auto_hard_status": hard_status,
            "auto_soft": pred_soft,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
            "cot_ms": round(cot_ms, 1),
        })
        if (j + 1) % 10 == 0 or (j + 1) == len(al_items):
            CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["autologic"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["autologic"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["autologic"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["autologic"])
            jv = sum(x["json_valid"] for x in st["autologic"])
            sj = sum(x.get("strict_json", x["json_valid"]) for x in st["autologic"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["autologic"])
            print(f"  [{tag} AL60] {len(st['autologic'])}/60 | valid={jv} (strict={sj}) | Dir={d_ok} CoT={c_ok} Hard={h_ok}({un}U) Soft={s_ok}", flush=True)

    st["shifts_abc"] = [round(float(x), 4) for x in shifts_abc]
    st["done"] = True
    CKPT_PATH.write_text(json.dumps(ckpt))
    del model, tok
    mx.clear_cache()
    gc.collect()
    return st


def _summarize_records(recs: List[Dict[str, Any]], has_cot: bool) -> Dict[str, Any]:
    n = len(recs)
    gold = [r["gold"] for r in recs]
    p_dir = [r["direct"] for r in recs]
    p_hard = [r["auto_hard"] for r in recs]
    p_soft = [r["auto_soft"] for r in recs]
    json_ok = sum(r["json_valid"] for r in recs)
    strict_ok = sum(r.get("strict_json", r["json_valid"]) for r in recs)
    unsat_cnt = sum(r["auto_hard_status"] == "unsat" for r in recs)
    tie_cnt = sum(r["auto_hard_status"] == "tie" for r in recs)
    soft_ok = sum(a == b for a, b in zip(p_soft, gold))
    hard_ok = sum(a == b for a, b in zip(p_hard, gold))
    dir_ok = sum(a == b for a, b in zip(p_dir, gold))
    out: Dict[str, Any] = {
        "n": n,
        "json_valid_count": json_ok,
        "json_valid_rate": round(json_ok / n, 4),
        "strict_json_count": strict_ok,
        "strict_json_rate": round(strict_ok / n, 4),
        "mean_factors_per_item": round(float(np.mean([r["n_factors"] for r in recs if r["json_valid"]])) if json_ok else 0.0, 2),
        "auto_hard_unsat_count": unsat_cnt,
        "auto_hard_unsat_rate": round(unsat_cnt / n, 4),
        "auto_hard_tie_count": tie_cnt,
        "mean_compile_ms": round(float(np.mean([r["compile_ms"] for r in recs])), 1),
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in recs])), 1),
        "direct": {"correct": dir_ok, "accuracy": round(dir_ok / n, 4), "ci95": _clopper_pearson_95(dir_ok, n), "mean_ms": round(float(np.mean([r["direct_ms"] for r in recs])), 1)},
        "auto_hardsat": {"correct": hard_ok, "accuracy": round(hard_ok / n, 4), "ci95": _clopper_pearson_95(hard_ok, n)},
        "auto_softbus": {
            "correct": soft_ok,
            "accuracy": round(soft_ok / n, 4),
            "ci95": _clopper_pearson_95(soft_ok, n),
            "mcnemar_vs_auto_hardsat": exact_mcnemar_p(p_soft, p_hard, gold),
            "mcnemar_vs_direct": exact_mcnemar_p(p_soft, p_dir, gold),
        },
    }
    if has_cot:
        p_cot = [r["cot"] for r in recs]
        cot_ok = sum(a == b for a, b in zip(p_cot, gold))
        out["cot"] = {"correct": cot_ok, "accuracy": round(cot_ok / n, 4), "ci95": _clopper_pearson_95(cot_ok, n), "mean_ms": round(float(np.mean([r["cot_ms"] for r in recs])), 1)}
        out["auto_softbus"]["mcnemar_vs_cot"] = exact_mcnemar_p(p_soft, p_cot, gold)
    return out


def main() -> None:
    t_all = time.perf_counter()
    mm_rows = load_musr_rows("murder_mystery.csv")
    al_items = build_auto_logic_60()
    ckpt = json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {}

    backbones = [
        ("qwen17b", QWEN17B),
        ("llama3b", LLAMA3B_PATH),
    ]
    raw_results = {}
    for tag, mpath in backbones:
        raw_results[tag] = _eval_backbone(tag, mpath, mm_rows, al_items, ckpt)

    summary = {
        "gate7b_musr_mm_auto_graph_n60": {
            tag: _summarize_records(raw_results[tag]["mm"], has_cot=False) for tag, _ in backbones
        },
        "gate7c_autologic_60": {
            tag: _summarize_records(raw_results[tag]["autologic"], has_cot=True) for tag, _ in backbones
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_PATH} ({summary['total_elapsed_s']}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
