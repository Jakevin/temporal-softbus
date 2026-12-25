#!/usr/bin/env python3
"""Gate 7D & 7E: Auto-Compiled Soft-Factor Graphs (`Auto-SoftBus`) on External Benchmarks.

Evaluates frozen `Qwen3-1.7B` and `Llama-3.2-3B-Instruct-4bit` with the unified
stdlib-only factor-graph solver (`temporal_softbus/auto_graph.py`) on two real,
public external benchmarks:

  - Gate 7D: External `TAUR-Lab/MuSR Team Allocation` (`n=60`, indices 16..75).
    Question-only per-option atomic requirement decomposition (`mode="requires"`),
    shared-prefix KV Soft-IR grounding with exact Sec. 3.1 null-passage shift
    delta_AB = 0.5 * (l_A^0 - l_B^0), solved via `build_requirement_factor_graph()`
    in Soft vs. Hard mode on the identical compiled graph.

  - Gate 7E: External `yale-nlp/FOLIO` validation split (`n=204`, EMNLP 2024;
    72 True, 63 False, 69 Uncertain). Conclusion-only requirement decomposition,
    shared-prefix KV Soft-IR grounding with exact Sec. 3.1 delta_AB, solved via
    `build_kleene3_factor_graph()` in THREE modes on the identical compiled graph:
      1) Auto-SoftBus (`hard_limit=False`, Tropical Kleene-3 conjunction),
      2) Auto-HardSAT (`hard_limit=True`, `hard_mode="unanimity"`, Logic-LM style),
      3) Auto-HardK3  (`hard_limit=True`, `hard_mode="kleene3"`, zero-UNSAT hard K3).

Paired `Direct` and `CoT` (`max_tokens=192`) baselines run on every item.
Checkpoint: `data/results/.gate7_external_ckpt.json` (deleted on clean finish).
Output:     `data/results/gate7_auto_graph_external.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate as lm_generate
from mlx_lm import load as lm_load
from mlx_lm.models.cache import make_prompt_cache

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_musr_gate0 import (
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    _softmax_np,
    exact_mcnemar_p,
    get_single_token_id,
    load_musr_rows,
    make_mc_prompt,
)
from repro.v7_auto_graph_experiments import (
    _clopper_pearson_95,
    _fmt_chat,
    _next_logits_np,
    _prefix_kv_logits,
    _run_direct_mc,
)
from temporal_softbus import (
    build_kleene3_factor_graph,
    build_requirement_factor_graph,
    solve_factor_graph,
)

FOLIO_PATH = TSB_ROOT / "data" / "folio_validation_204.jsonl"
FOLIO_SOURCE_URL = "https://raw.githubusercontent.com/Yale-LILY/FOLIO/main/data/v0.0/folio-validation.jsonl"
OUT_PATH = RESULTS_DIR / "gate7_auto_graph_external.json"
CKPT_PATH = RESULTS_DIR / ".gate7_external_ckpt.json"

TA_CANDS = ["Option A", "Option B", "Option C"]
FOLIO_CANDS = ["True", "False", "Uncertain"]
FOLIO_LABELS = {"True": 0, "False": 1, "Uncertain": 2}


def load_folio_items(path: Path = FOLIO_PATH) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        premises = [p.strip() for p in raw["premises"] if p.strip()]
        numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(premises))
        conclusion = raw["conclusion"].strip()
        label = raw["label"].strip()
        if label not in FOLIO_LABELS:
            continue
        items.append({
            "idx": idx,
            "premises_text": numbered,
            "conclusion": conclusion,
            "passage": f"Premises:\n{numbered}\n\nConclusion: {conclusion}",
            "question": "Based strictly on the premises above, is the conclusion True, False, or Uncertain?",
            "choices": list(FOLIO_CANDS),
            "answer_index": FOLIO_LABELS[label],
            "answer_label": label,
        })
    return items


def _run_cot_mc_192(model: Any, tok: Any, passage: str, question: str, choices: Sequence[str]) -> Tuple[int, float]:
    sys_msg = "Think concisely step by step, then conclude with 'Answer: X' where X is a single capital letter."
    pr = _fmt_chat(tok, make_mc_prompt(passage, question, list(choices), cot=True), sys_msg)
    t0 = time.perf_counter()
    txt = lm_generate(model, tok, prompt=pr, max_tokens=192, verbose=False)
    ms = 1000.0 * (time.perf_counter() - t0)
    valid = "".join(LETTERS[: len(choices)])
    m = re.findall(rf"(?:answer|final answer|choice)\s*(?:is|:)?\s*\**\[?\(?([{valid}])\)?\]?\**", txt, flags=re.I)
    if m:
        pred = LETTERS.index(m[-1].upper())
    else:
        tail = re.findall(rf"\b([{valid}])\b", txt[-40:])
        pred = LETTERS.index(tail[-1].upper()) if tail else 0
    return int(pred), ms


def _compute_null_shift_ta(model: Any, tok: Any, ids_abc: List[int]) -> np.ndarray:
    """Exact Sec. 3.1 null-passage shift delta_AB = 0.5 * (l_A^0 - l_B^0) matching TA grounding verbatim."""
    sys_m = "Evaluate whether the story supports the statement. Output ONLY A, B, or C."
    p_null = (
        "Story:\nAlex, Mia, and Olivia met briefly in the office before lunch.\n\n"
        "Statement: Alex is skilled and well-suited for the task.\n"
        "Does the story support or contradict this statement?\n"
        "A) YES, CLEARLY SUPPORTS\n"
        "B) NO, CLEARLY CONTRADICTS / POOR FIT\n"
        "C) NEUTRAL / NOT CLEARLY STATED\n"
        "Answer:"
    )
    l1 = _next_logits_np(model, tok, _fmt_chat(tok, p_null, sys_m), ids_abc)
    sh = 0.5 * (l1[0] - l1[1])
    return np.array([sh, -sh, 0.0], dtype=np.float64)


def _compute_null_shift_folio(model: Any, tok: Any, ids_abc: List[int]) -> np.ndarray:
    """Exact Sec. 3.1 null-passage shift delta_AB = 0.5 * (l_A^0 - l_B^0) matching FOLIO grounding verbatim."""
    sys_g = "Evaluate logical entailment from the premises. Output ONLY A, B, or C."
    p_null = (
        "Premises:\n1. Alex read a book at the library.\n\n"
        "Claim: Jordan visited the park.\n"
        "Does the claim follow from the premises?\n"
        "A) YES, LOGICALLY ENTAILED (TRUE)\n"
        "B) NO, LOGICALLY CONTRADICTED (FALSE)\n"
        "C) UNCERTAIN (NEITHER ENTAILED NOR CONTRADICTED)\n"
        "Answer:"
    )
    l0 = _next_logits_np(model, tok, _fmt_chat(tok, p_null, sys_g), ids_abc)
    sh = 0.5 * (l0[0] - l0[1])
    return np.array([sh, -sh, 0.0], dtype=np.float64)


def _parse_string_list_json(raw: str, key: str, max_items: int) -> Tuple[List[str], bool]:
    """Parse `{"<key>": ["...", ...]}`; on truncation recover complete quoted strings only."""
    cleaned = re.sub(r"```(?:json)?\s*(.*?)```", r"\1", raw.strip(), flags=re.S | re.I).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and isinstance(obj.get(key), list):
            items = [str(x).strip() for x in obj[key] if isinstance(x, str) and len(x.strip()) > 4][:max_items]
            if items:
                return items, True
    except Exception:
        pass
    m_arr = re.search(rf"\"{re.escape(key)}\"\s*:\s*\[(.*)", cleaned, flags=re.S)
    if m_arr:
        # Zero-fabrication recovery: extract only syntactically closed string literals
        items = [s.strip() for s in re.findall(r"\"([^\"]{5,160})\"", m_arr.group(1))][:max_items]
        if items:
            return items, False
    return [], False


def _ground_ta_statements(
    model: Any,
    tok: Any,
    story: str,
    stmts: Sequence[str],
    ids_abc: List[int],
    shifts: np.ndarray,
) -> Dict[str, Tuple[float, float, float]]:
    sys_m = "Evaluate whether the story supports the statement. Output ONLY A, B, or C."
    prefix_user = f"Story:\n{story}\n\n"
    sentinel = "__TSB_MARK__"
    full_tpl = _fmt_chat(tok, prefix_user + sentinel, sys_m)
    prefix_str = full_tpl.split(sentinel)[0]
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    cache = make_prompt_cache(model)
    _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=cache)
    mx.eval([c.keys for c in cache if hasattr(c, "keys") and c.keys is not None])
    plen = len(prefix_ids)
    out: Dict[str, Tuple[float, float, float]] = {}
    for st in stmts:
        suf = (
            f"Statement: {st}\n"
            "Does the story support or contradict this statement?\n"
            "A) YES, CLEARLY SUPPORTS\n"
            "B) NO, CLEARLY CONTRADICTS / POOR FIT\n"
            "C) NEUTRAL / NOT CLEARLY STATED\n"
            "Answer:"
        )
        tf = _fmt_chat(tok, prefix_user + suf, sys_m)
        if tf.startswith(prefix_str):
            sids = tok.encode(tf[len(prefix_str):], add_special_tokens=False)
            lg = _prefix_kv_logits(model, cache, plen, sids, ids_abc)
        else:
            lg = _next_logits_np(model, tok, tf, ids_abc)
        p = _softmax_np(lg - shifts)
        out[st] = (float(p[1]), float(p[0]), float(p[2]))  # (p_F, p_T, p_U)
    return out


def _ground_folio_checks(
    model: Any,
    tok: Any,
    premises_text: str,
    checks: Sequence[str],
    ids_abc: List[int],
    shifts: np.ndarray,
) -> List[Dict[str, Any]]:
    sys_g = "Evaluate logical entailment from the premises. Output ONLY A, B, or C."
    prefix_user = f"Premises:\n{premises_text}\n\n"
    sentinel = "__TSB_MARK__"
    full_tpl = _fmt_chat(tok, prefix_user + sentinel, sys_g)
    prefix_str = full_tpl.split(sentinel)[0]
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    cache = make_prompt_cache(model)
    _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=cache)
    mx.eval([c.keys for c in cache if hasattr(c, "keys") and c.keys is not None])
    plen = len(prefix_ids)
    out: List[Dict[str, Any]] = []
    for ck in checks:
        suf = (
            f"Claim: {ck}\n"
            "Does the claim follow from the premises?\n"
            "A) YES, LOGICALLY ENTAILED (TRUE)\n"
            "B) NO, LOGICALLY CONTRADICTED (FALSE)\n"
            "C) UNCERTAIN (NEITHER ENTAILED NOR CONTRADICTED)\n"
            "Answer:"
        )
        tf = _fmt_chat(tok, prefix_user + suf, sys_g)
        if tf.startswith(prefix_str):
            sids = tok.encode(tf[len(prefix_str):], add_special_tokens=False)
            lg = _prefix_kv_logits(model, cache, plen, sids, ids_abc)
        else:
            lg = _next_logits_np(model, tok, tf, ids_abc)
        p = _softmax_np(lg - shifts)
        out.append({"statement": ck, "p_T": float(p[0]), "p_F": float(p[1]), "p_U": float(p[2])})
    return out


def _summarize_ta(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    gold = [r["gold"] for r in recs]
    p_dir = [r["direct"] for r in recs]
    p_cot = [r["cot"] for r in recs]
    p_hard = [r["auto_hard"] for r in recs]
    p_soft = [r["auto_soft"] for r in recs]
    json_ok = sum(r["json_valid"] for r in recs)
    strict_ok = sum(r["strict_json"] for r in recs)
    unsat_cnt = sum(r["auto_hard_status"] == "unsat" for r in recs)
    tie_cnt = sum(r["auto_hard_status"] == "tie" for r in recs)
    soft_ok = sum(a == b for a, b in zip(p_soft, gold))
    hard_ok = sum(a == b for a, b in zip(p_hard, gold))
    dir_ok = sum(a == b for a, b in zip(p_dir, gold))
    cot_ok = sum(a == b for a, b in zip(p_cot, gold))
    return {
        "n": n,
        "json_valid_count": json_ok,
        "json_valid_rate": round(json_ok / n, 4),
        "strict_json_count": strict_ok,
        "strict_json_rate": round(strict_ok / n, 4),
        "mean_unique_statements": round(float(np.mean([r["n_unique"] for r in recs])), 2),
        "auto_hard_unsat_count": unsat_cnt,
        "auto_hard_unsat_rate": round(unsat_cnt / n, 4),
        "auto_hard_tie_count": tie_cnt,
        "mean_compile_ms": round(float(np.mean([r["compile_ms"] for r in recs])), 1),
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in recs])), 1),
        "direct": {
            "correct": dir_ok,
            "accuracy": round(dir_ok / n, 4),
            "ci95": _clopper_pearson_95(dir_ok, n),
            "mean_ms": round(float(np.mean([r["direct_ms"] for r in recs])), 1),
        },
        "cot": {
            "correct": cot_ok,
            "accuracy": round(cot_ok / n, 4),
            "ci95": _clopper_pearson_95(cot_ok, n),
            "mean_ms": round(float(np.mean([r["cot_ms"] for r in recs])), 1),
        },
        "auto_hardsat": {
            "correct": hard_ok,
            "accuracy": round(hard_ok / n, 4),
            "ci95": _clopper_pearson_95(hard_ok, n),
        },
        "auto_softbus": {
            "correct": soft_ok,
            "accuracy": round(soft_ok / n, 4),
            "ci95": _clopper_pearson_95(soft_ok, n),
            "mcnemar_vs_auto_hardsat": exact_mcnemar_p(p_soft, p_hard, gold),
            "mcnemar_vs_direct": exact_mcnemar_p(p_soft, p_dir, gold),
            "mcnemar_vs_cot": exact_mcnemar_p(p_soft, p_cot, gold),
        },
        "pred_dist_softbus": {TA_CANDS[i]: sum(p == i for p in p_soft) for i in range(3)},
        "gold_dist": {TA_CANDS[i]: sum(g == i for g in gold) for i in range(3)},
    }


def _summarize_folio(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    gold = [r["gold"] for r in recs]
    p_dir = [r["direct"] for r in recs]
    p_cot = [r["cot"] for r in recs]
    p_hard_u = [r["auto_hard_unanimity"] for r in recs]
    p_hard_k3 = [r["auto_hard_k3"] for r in recs]
    p_soft = [r["auto_soft"] for r in recs]
    json_ok = sum(r["json_valid"] for r in recs)
    strict_ok = sum(r["strict_json"] for r in recs)
    unsat_cnt = sum(r["auto_hard_status"] == "unsat" for r in recs)
    soft_ok = sum(a == b for a, b in zip(p_soft, gold))
    hu_ok = sum(a == b for a, b in zip(p_hard_u, gold))
    hk_ok = sum(a == b for a, b in zip(p_hard_k3, gold))
    dir_ok = sum(a == b for a, b in zip(p_dir, gold))
    cot_ok = sum(a == b for a, b in zip(p_cot, gold))
    return {
        "n": n,
        "json_valid_count": json_ok,
        "json_valid_rate": round(json_ok / n, 4),
        "strict_json_count": strict_ok,
        "strict_json_rate": round(strict_ok / n, 4),
        "mean_checks_per_item": round(float(np.mean([r["n_checks"] for r in recs])), 2),
        "auto_hard_unsat_count": unsat_cnt,
        "auto_hard_unsat_rate": round(unsat_cnt / n, 4),
        "mean_compile_ms": round(float(np.mean([r["compile_ms"] for r in recs])), 1),
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in recs])), 1),
        "direct": {
            "correct": dir_ok,
            "accuracy": round(dir_ok / n, 4),
            "ci95": _clopper_pearson_95(dir_ok, n),
            "mean_ms": round(float(np.mean([r["direct_ms"] for r in recs])), 1),
        },
        "cot": {
            "correct": cot_ok,
            "accuracy": round(cot_ok / n, 4),
            "ci95": _clopper_pearson_95(cot_ok, n),
            "mean_ms": round(float(np.mean([r["cot_ms"] for r in recs])), 1),
        },
        "auto_hardsat_unanimity": {
            "correct": hu_ok,
            "accuracy": round(hu_ok / n, 4),
            "ci95": _clopper_pearson_95(hu_ok, n),
        },
        "auto_hard_k3": {
            "correct": hk_ok,
            "accuracy": round(hk_ok / n, 4),
            "ci95": _clopper_pearson_95(hk_ok, n),
        },
        "auto_softbus": {
            "correct": soft_ok,
            "accuracy": round(soft_ok / n, 4),
            "ci95": _clopper_pearson_95(soft_ok, n),
            "mcnemar_vs_auto_hardsat_unanimity": exact_mcnemar_p(p_soft, p_hard_u, gold),
            "mcnemar_vs_auto_hard_k3": exact_mcnemar_p(p_soft, p_hard_k3, gold),
            "mcnemar_vs_direct": exact_mcnemar_p(p_soft, p_dir, gold),
            "mcnemar_vs_cot": exact_mcnemar_p(p_soft, p_cot, gold),
        },
        "pred_dist_softbus": {FOLIO_CANDS[i]: sum(p == i for p in p_soft) for i in range(3)},
        "gold_dist": {FOLIO_CANDS[i]: sum(g == i for g in gold) for i in range(3)},
    }


def _eval_backbone(
    tag: str,
    model_path: str,
    ta_rows: List[Dict[str, Any]],
    folio_items: List[Dict[str, Any]],
    ckpt: Dict[str, Any],
    *,
    pilot_n: int = 0,
) -> Dict[str, Any]:
    if not pilot_n and tag in ckpt and ckpt[tag].get("done"):
        print(f"Skipping {tag} (loaded from checkpoint)", flush=True)
        return ckpt[tag]

    st = ckpt.setdefault(tag, {"ta": [], "folio": [], "done": False})
    print(f"\n=== Loading {tag}: {model_path} (pilot={pilot_n}) ===", flush=True)
    model, tok = lm_load(model_path)
    ids_abc = [get_single_token_id(tok, x) for x in ("A", "B", "C")]

    sh_ta = _compute_null_shift_ta(model, tok, ids_abc)
    sh_fo = _compute_null_shift_folio(model, tok, ids_abc)
    print(f"  [{tag}] null shifts TA={np.round(sh_ta, 3).tolist()} | FOLIO={np.round(sh_fo, 3).tolist()}", flush=True)
    st["shifts_ta"] = [round(float(x), 4) for x in sh_ta]
    st["shifts_folio"] = [round(float(x), 4) for x in sh_fo]

    # Gate 7D: External MuSR Team Allocation (indices 16..75, n=60)
    sys_ta = 'Output ONLY compact single-line JSON: {"requirements":["short verifiable condition", ...]}. No prose, no markdown.'
    ta_indices = list(range(16, 16 + pilot_n)) if pilot_n else list(range(16, 76))
    done_ta = {r["idx"] for r in st["ta"]}
    for j, ri in enumerate(ta_indices):
        if ri in done_ta:
            continue
        r = ta_rows[ri]
        t0 = time.perf_counter()
        opt_reqs: Dict[str, List[str]] = {}
        all_strict = True
        tc0 = time.perf_counter()
        for i, cname in enumerate(TA_CANDS):
            u = (
                f"Question: {r['question']}\n"
                f"Candidate assignment ({cname}): {r['choices'][i]}\n"
                "Decompose this candidate assignment into its atomic verifiable conditions: "
                "(1) each person is skilled at their assigned role, and (2) any two people assigned to the same role work well together. "
                'Output JSON {"requirements": ["...", ...]}.'
            )
            raw = lm_generate(model, tok, prompt=_fmt_chat(tok, u, sys_ta), max_tokens=160, verbose=False)
            reqs, strict_i = _parse_string_list_json(raw, "requirements", 6)
            all_strict = all_strict and strict_i
            opt_reqs[cname] = reqs
        comp_ms = 1000.0 * (time.perf_counter() - tc0)
        uniq = list(dict.fromkeys(s for reqs in opt_reqs.values() for s in reqs))
        json_valid = bool(uniq)
        if json_valid:
            gr_map = _ground_ta_statements(model, tok, r["narrative"], uniq, ids_abc, sh_ta)
            grounded_by_cand = {
                cname: [
                    {"statement": s, "p_F": gr_map[s][0], "p_T": gr_map[s][1], "p_U": gr_map[s][2]}
                    for s in opt_reqs[cname]
                ]
                for cname in TA_CANDS
            }
            spec = build_requirement_factor_graph(TA_CANDS, grounded_by_cand)
            rs = solve_factor_graph(spec, hard_limit=False)
            rh = solve_factor_graph(spec, hard_limit=True)
            pred_soft, pred_hard = rs.pred_idx, rh.pred_idx
            hard_status = rh.status
        else:
            pred_fb, _ = _run_direct_mc(model, tok, r["narrative"], r["question"], r["choices"], ids_abc)
            pred_soft, pred_hard = pred_fb, pred_fb
            hard_status = "json_fail"
        tot_ms = 1000.0 * (time.perf_counter() - t0)
        pred_dir, dir_ms = _run_direct_mc(model, tok, r["narrative"], r["question"], r["choices"], ids_abc)
        pred_cot, cot_ms = _run_cot_mc_192(model, tok, r["narrative"], r["question"], r["choices"])
        st["ta"].append({
            "idx": ri,
            "gold": int(r["answer_index"]),
            "json_valid": bool(json_valid),
            "strict_json": bool(all_strict and all(opt_reqs.values())),
            "n_unique": len(uniq),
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
        if (j + 1) % 10 == 0 or (j + 1) == len(ta_indices):
            if not pilot_n:
                CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["ta"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["ta"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["ta"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["ta"])
            sj = sum(x["strict_json"] for x in st["ta"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["ta"])
            print(f"  [{tag} TA] {len(st['ta'])}/{len(ta_indices)} | strict={sj} | Dir={d_ok} CoT={c_ok} Hard={h_ok}({un}U) Soft={s_ok}", flush=True)

    # Gate 7E: Official Yale NLP FOLIO validation split (n=204)
    sys_fo = 'Output ONLY compact single-line JSON: {"requirements":["atomic condition <=12 words", ...]}. 1 to 3 conditions. No prose.'
    f_items = folio_items[:pilot_n] if pilot_n else folio_items
    done_f = {r["idx"] for r in st["folio"]}
    for j, it in enumerate(f_items):
        idx = it["idx"]
        if idx in done_f:
            continue
        t0 = time.perf_counter()
        tc0 = time.perf_counter()
        u = (
            f"Conclusion: {it['conclusion']}\n"
            "Decompose this Conclusion into 1 to 3 atomic conditions that must ALL hold for the Conclusion to be True "
            '(if already atomic, emit 1-2 paraphrases/conditions). Output JSON {"requirements": ["...", ...]}.'
        )
        raw = lm_generate(model, tok, prompt=_fmt_chat(tok, u, sys_fo), max_tokens=120, verbose=False)
        subs, strict_ok = _parse_string_list_json(raw, "requirements", 3)
        comp_ms = 1000.0 * (time.perf_counter() - tc0)
        checks = [it["conclusion"]] + [s for s in subs if s.lower() != it["conclusion"].lower()][:2]
        grounded_checks = _ground_folio_checks(model, tok, it["premises_text"], checks, ids_abc, sh_fo)
        spec_u = build_kleene3_factor_graph(grounded_checks, hard_mode="unanimity")
        spec_k = build_kleene3_factor_graph(grounded_checks, hard_mode="kleene3")
        rs = solve_factor_graph(spec_u, hard_limit=False)
        rh_u = solve_factor_graph(spec_u, hard_limit=True)
        rh_k = solve_factor_graph(spec_k, hard_limit=True)
        tot_ms = 1000.0 * (time.perf_counter() - t0)
        pred_dir, dir_ms = _run_direct_mc(model, tok, it["passage"], it["question"], it["choices"], ids_abc)
        pred_cot, cot_ms = _run_cot_mc_192(model, tok, it["passage"], it["question"], it["choices"])
        st["folio"].append({
            "idx": idx,
            "gold": int(it["answer_index"]),
            "json_valid": bool(subs),
            "strict_json": bool(strict_ok),
            "n_checks": len(checks),
            "direct": pred_dir,
            "cot": pred_cot,
            "auto_hard_unanimity": rh_u.pred_idx,
            "auto_hard_status": rh_u.status,
            "auto_hard_k3": rh_k.pred_idx,
            "auto_soft": rs.pred_idx,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
            "cot_ms": round(cot_ms, 1),
        })
        if (j + 1) % 20 == 0 or (j + 1) == len(f_items):
            if not pilot_n:
                CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["folio"])
            hu_ok = sum(x["auto_hard_unanimity"] == x["gold"] for x in st["folio"])
            hk_ok = sum(x["auto_hard_k3"] == x["gold"] for x in st["folio"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["folio"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["folio"])
            sj = sum(x["strict_json"] for x in st["folio"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["folio"])
            dist = Counter(FOLIO_CANDS[x["auto_soft"]] for x in st["folio"])
            print(f"  [{tag} FOLIO] {len(st['folio'])}/{len(f_items)} | strict={sj} | Dir={d_ok} CoT={c_ok} HardU={hu_ok}({un}U) HardK3={hk_ok} Soft={s_ok} | dist={dict(dist)}", flush=True)

    if not pilot_n:
        st["done"] = True
        CKPT_PATH.write_text(json.dumps(ckpt))
    del model, tok
    mx.clear_cache()
    gc.collect()
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    args = ap.parse_args()

    t_all = time.perf_counter()
    ta_rows = load_musr_rows("team_allocation.csv")
    folio_items = load_folio_items()
    folio_sha = hashlib.sha256(FOLIO_PATH.read_bytes()).hexdigest()
    print(f"Loaded TA={len(ta_rows)}, FOLIO={len(folio_items)} (sha256={folio_sha[:12]}...)", flush=True)

    ckpt = {} if args.pilot else (json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {})
    backbones = [
        ("qwen17b", QWEN17B),
        ("llama3b", LLAMA3B_PATH),
    ]
    raw_results = {}
    for tag, mpath in backbones:
        raw_results[tag] = _eval_backbone(tag, mpath, ta_rows, folio_items, ckpt, pilot_n=args.pilot)

    summary = {
        "pilot_n": args.pilot,
        "folio_source_url": FOLIO_SOURCE_URL,
        "folio_sha256": folio_sha,
        "null_shifts": {
            tag: {"ta": raw_results[tag]["shifts_ta"], "folio": raw_results[tag]["shifts_folio"]}
            for tag, _ in backbones
        },
        "gate7d_musr_ta_auto_graph_n60": {
            tag: _summarize_ta(raw_results[tag]["ta"]) for tag, _ in backbones
        },
        "gate7e_folio_val_n204": {
            tag: _summarize_folio(raw_results[tag]["folio"]) for tag, _ in backbones
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    if args.pilot:
        print(json.dumps(summary, indent=2), flush=True)
    else:
        OUT_PATH.write_text(json.dumps(summary, indent=2))
        if CKPT_PATH.exists():
            CKPT_PATH.unlink()
        print(f"\nSaved {OUT_PATH} ({summary['total_elapsed_s']}s)", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
