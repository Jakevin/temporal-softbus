#!/usr/bin/env python3
"""Gate 7F-Official: Full official BBH logical_deduction_five_objects (n=250).

Source: https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/logical_deduction_five_objects.json
Evaluates ALL 250 official items (zero subsampling) across BOTH Qwen3-1.7B and
Llama-3.2-3B-4bit using the exact same permutation_order IR family, symmetric
swap-averaged Soft-IR, Direct, Auto-HardSAT, and uniform CoT-512 pipeline as
`repro/v7_scale_ta_and_bbh.py`.

Checkpoint: `data/results/.gate7_bbh250_ckpt.json` (deleted on clean finish).
Output:     `data/results/gate7_bbh250_official.json`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import generate as lm_generate
from mlx_lm import load as lm_load

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_musr_gate0 import (
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    _softmax_np,
    get_single_token_id,
)
from repro.v7_auto_graph_experiments import (
    _fmt_chat,
    _next_logits_np,
    _run_direct_mc,
)
from repro.v7_scale_ta_and_bbh import (
    _extract_entity_names,
    _run_cot_mc_512,
    _summarize_records,
)
from temporal_softbus import (
    build_permutation_order_factor_graph,
    solve_factor_graph,
)

BBH_OFFICIAL_PATH = TSB_ROOT / "data" / "bbh_official_250.json"
BBH_OFFICIAL_URL = (
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/"
    "logical_deduction_five_objects.json"
)
BBH_BOILERPLATE = (
    "The following paragraphs each describe a set of five objects arranged in a fixed order. "
    "The statements are logically consistent within each paragraph."
)
OUT_PATH = RESULTS_DIR / "gate7_bbh250_official.json"
CKPT_PATH = RESULTS_DIR / ".gate7_bbh250_ckpt.json"


def load_official_bbh_250() -> List[Dict[str, Any]]:
    raw = json.loads(BBH_OFFICIAL_PATH.read_text(encoding="utf-8"))
    exs = raw["examples"]
    assert len(exs) == 250, f"Expected 250 official BBH items, got {len(exs)}"
    items: List[Dict[str, Any]] = []
    for idx, ex in enumerate(exs):
        inp = ex["input"].strip()
        parts = re.split(r"\nOptions:\n", inp, maxsplit=1)
        assert len(parts) == 2, f"Missing Options block at idx={idx}"
        passage, opts_str = parts[0].strip(), parts[1].strip()
        if passage.startswith(BBH_BOILERPLATE):
            passage = passage[len(BBH_BOILERPLATE):].strip()
        opt_lines = [ln.strip() for ln in opts_str.splitlines() if ln.strip()]
        assert len(opt_lines) == 5, f"Expected 5 options at idx={idx}, got {len(opt_lines)}"
        choices: List[str] = []
        for li, ln in enumerate(opt_lines):
            m = re.match(rf"^\({LETTERS[li]}\)\s*(.+)$", ln)
            assert m, f"Malformed option line {ln!r} at idx={idx}"
            choices.append(m.group(1).strip())
        tm = re.match(r"^\(([A-E])\)$", ex["target"].strip())
        assert tm, f"Malformed target {ex['target']!r} at idx={idx}"
        gold = int(LETTERS.index(tm.group(1)))
        items.append({"idx": idx, "input": passage, "choices": choices, "gold": gold})
    return items


def _eval_backbone(
    tag: str,
    model_path: str,
    bbh_items: List[Dict[str, Any]],
    ckpt: Dict[str, Any],
) -> Dict[str, Any]:
    if tag in ckpt and ckpt[tag].get("done"):
        print(f"Skipping {tag} (loaded from checkpoint)", flush=True)
        return ckpt[tag]

    st = ckpt.setdefault(tag, {"bbh": [], "done": False})
    print(f"\n=== Loading {tag}: {model_path} ===", flush=True)
    model, tok = lm_load(model_path)
    ids_abc = [get_single_token_id(tok, x) for x in ("A", "B", "C")]
    ids_5 = [get_single_token_id(tok, x) for x in ("A", "B", "C", "D", "E")]

    sys_ax = 'Output ONLY compact single-line JSON: {"rank_1":"<adjective>","rank_5":"<opposite adjective>"}. Output ONLY opposite ordering adjectives, never object nouns. No prose.'
    sys_p = "Answer strictly based on the single sentence. Output ONLY A, B, or C."
    sys_r = "Answer strictly based on the prompt. Output ONLY A, B, C, D, or E."
    done_bbh = {r["idx"] for r in st["bbh"]}
    for j, it in enumerate(bbh_items):
        idx = it["idx"]
        if idx in done_bbh:
            continue
        t0 = time.perf_counter()
        ents, pred_suf = _extract_entity_names(it["choices"])
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", it["input"].strip()) if s.strip()]
        clue_sents = sents[1:] if len(sents) > 1 else sents

        tc0 = time.perf_counter()
        u_ax = (
            "Map a 5-item ranking phrase into its natural opposite extreme ordering adjectives (rank_1 and rank_5):\n"
            '- "is the leftmost" -> {"rank_1":"leftmost","rank_5":"rightmost"}\n'
            '- "is the second-oldest" -> {"rank_1":"newest","rank_5":"oldest"}\n'
            '- "finished third" -> {"rank_1":"first","rank_5":"last"}\n'
            '- "is the cheapest" -> {"rank_1":"most expensive","rank_5":"cheapest"}\n'
            f'Now map: "{pred_suf}"\nJSON:'
        )
        raw_ax = lm_generate(model, tok, prompt=_fmt_chat(tok, u_ax, sys_ax), max_tokens=40, verbose=False)
        comp_ms = 1000.0 * (time.perf_counter() - tc0)
        cleaned = re.sub(r"```(?:json)?\s*(.*?)```", r"\1", raw_ax.strip(), flags=re.S | re.I).strip()
        low_lbl, high_lbl = "first", "last"
        strict_ok = False
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict) and obj.get("rank_1") and obj.get("rank_5"):
                low_lbl = str(obj["rank_1"]).strip()
                high_lbl = str(obj["rank_5"]).strip()
                strict_ok = True
        except Exception:
            pass

        utr = (
            f"A 5-item ranking runs from 1st ({low_lbl}) to 5th ({high_lbl}).\n"
            f"Which exact position does the phrase \"{pred_suf}\" ask for?\n"
            f"A) 1st ({low_lbl})\nB) 2nd (second from {low_lbl})\nC) 3rd (middle)\n"
            f"D) 4th (second from {high_lbl})\nE) 5th ({high_lbl})\nAnswer:"
        )
        tr_probs = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, utr, sys_r), ids_5))

        pair_f = []
        rank_f = []
        for cs in clue_sents:
            csl = cs.lower()
            mentioned = [i for i, en in enumerate(ents) if re.search(rf"\b{re.escape(en.lower())}\b", csl)]
            if len(mentioned) == 2:
                a, b = mentioned[0], mentioned[1]
                u1 = f"Sentence: {cs}\nWhich one is closer to '{low_lbl}' (and NOT '{high_lbl}')?\nA) {ents[a]}\nB) {ents[b]}\nC) Neither / unclear\nAnswer:"
                u2 = f"Sentence: {cs}\nWhich one is closer to '{low_lbl}' (and NOT '{high_lbl}')?\nA) {ents[b]}\nB) {ents[a]}\nC) Neither / unclear\nAnswer:"
                p1 = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, u1, sys_p), ids_abc))
                p2 = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, u2, sys_p), ids_abc))
                p_ab = 0.5 * (p1[0] + p2[1])
                p_ba = 0.5 * (p1[1] + p2[0])
                p_u = 0.5 * (p1[2] + p2[2])
                pair_f.append((a, b, (float(p_ba), float(p_ab), float(p_u))))
            elif len(mentioned) == 1:
                a = mentioned[0]
                ur = (
                    f"Sentence: {cs}\n"
                    f"Among 5 positions from 1 ({low_lbl}) to 5 ({high_lbl}), which exact position does {ents[a]} occupy?\n"
                    f"A) 1st ({low_lbl})\nB) 2nd (second from {low_lbl})\nC) 3rd (middle)\n"
                    f"D) 4th (second from {high_lbl})\nE) 5th ({high_lbl})\nAnswer:"
                )
                pr = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, ur, sys_r), ids_5))
                rank_f.append((a, [float(x) for x in pr]))

        spec = build_permutation_order_factor_graph(ents, pair_f, rank_f, [float(x) for x in tr_probs])
        rs = solve_factor_graph(spec, hard_limit=False)
        rh = solve_factor_graph(spec, hard_limit=True)
        tot_ms = 1000.0 * (time.perf_counter() - t0)

        pred_dir, dir_ms = _run_direct_mc(model, tok, it["input"], "Which of the following statements is true?", it["choices"], ids_5)
        pred_cot, cot_ms, cot_tr, cot_pa = _run_cot_mc_512(model, tok, it["input"], "Which of the following statements is true?", it["choices"])

        st["bbh"].append({
            "idx": idx,
            "gold": int(it["gold"]),
            "json_valid": bool(strict_ok or (pair_f or rank_f)),
            "strict_json": bool(strict_ok),
            "n_clauses": len(pair_f) + len(rank_f),
            "direct": pred_dir,
            "cot": pred_cot,
            "cot_trunc": bool(cot_tr),
            "cot_parsed": bool(cot_pa),
            "auto_hard": rh.pred_idx,
            "auto_hard_status": rh.status,
            "auto_soft": rs.pred_idx,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
            "cot_ms": round(cot_ms, 1),
        })
        if (j + 1) % 25 == 0 or (j + 1) == len(bbh_items):
            CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["bbh"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["bbh"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["bbh"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["bbh"])
            ct = sum(x["cot_trunc"] for x in st["bbh"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["bbh"])
            sj = sum(x["strict_json"] for x in st["bbh"])
            print(f"  [{tag} BBH-250] {len(st['bbh'])}/{len(bbh_items)} | strict={sj} | Dir={d_ok} CoT512={c_ok}({ct}tr) Hard={h_ok}({un}U) Soft={s_ok}", flush=True)

    st["done"] = True
    CKPT_PATH.write_text(json.dumps(ckpt))
    del model, tok
    mx.clear_cache()
    gc.collect()
    return st


def main() -> None:
    t_all = time.perf_counter()
    bbh_items = load_official_bbh_250()
    bbh_sha = hashlib.sha256(BBH_OFFICIAL_PATH.read_bytes()).hexdigest()
    print(f"Loaded official BBH={len(bbh_items)} (sha256={bbh_sha})", flush=True)

    ckpt = json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {}
    backbones = [
        ("qwen17b", QWEN17B),
        ("llama3b", LLAMA3B_PATH),
    ]
    raw_results = {}
    for tag, mpath in backbones:
        raw_results[tag] = _eval_backbone(tag, mpath, bbh_items, ckpt)

    summary = {
        "bbh_source_url": BBH_OFFICIAL_URL,
        "bbh_sha256": bbh_sha,
        "gate7f_ext_bbh_ld5_n250": {
            tag: _summarize_records(raw_results[tag]["bbh"], has_unique=True) for tag, _ in backbones
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()
    print(f"\nSaved {OUT_PATH} ({summary['total_elapsed_s']}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
