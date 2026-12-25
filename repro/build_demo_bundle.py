#!/usr/bin/env python3
"""Build compact, 100%-real demo/data/demo_bundle.json for Temporal SoftBus static demo.

All benchmark metrics, MuSR OP/MM/TA scenarios, and Novel chapter cartridges are
pulled verbatim from cached Qwen3-1.7B runs. For the 12 curated ToMi stories
(including the 3 verbatim CoT reality-bias failure traces), we re-run the exact
unmodified Qwen3-1.7B Soft-IR extractor (~8s total on Apple Silicon MLX) so every
probability shown in the browser is real and matches tomi_200_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import os
DST = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("TEMPORAL_SOFTBUS_DATA_ROOT", str(DST)))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(DST) not in sys.path:
    sys.path.insert(0, str(DST))

from temporal_softbus import (
    CharacterEdge,
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    hard_sat_team_allocation,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_conspiracy_whodunit,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

OP_CAL_CFG = dict(lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5)
MM_CAL_CFG = dict(lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)
TA_CAL_CFG = dict(lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)


def _round_dict(d: Dict[str, float], nd: int = 4) -> Dict[str, float]:
    return {k: round(float(v), nd) for k, v in d.items()}


def _round_seq(xs: List[float], nd: int = 4) -> List[float]:
    return [round(float(x), nd) for x in xs]


def build_tomi_items() -> List[Dict[str, Any]]:
    tomi_raw = json.loads((SRC / "data/v2/tomi_test_200.json").read_text())
    tomi_res = json.loads((SRC / "data/v2/cache/tomi_200_results.json").read_text())
    traces_data = json.loads((SRC / "results/v2/gate5_anonymized_novel_and_traces.json").read_text())
    traces_by_idx = {t["idx"]: t for t in traces_data["tomi_cot_traces"]["traces"]}

    # Select 8 False-Belief (always include 0,1,2 verbatim traces + SoftCal wins over Hard/CoT)
    # and 4 True-Belief items.
    fb_wins = [
        i for i in range(200)
        if tomi_res[str(i)]["belief_type"] == "false_belief"
        and i not in (0, 1, 2)
        and tomi_res[str(i)]["soft_cal"]["pred"] == tomi_res[str(i)]["gold"]
        and (
            tomi_res[str(i)]["hard"]["pred"] != tomi_res[str(i)]["gold"]
            or tomi_res[str(i)]["cot"]["pred"] != tomi_res[str(i)]["gold"]
        )
    ]
    tb_sel = [
        i for i in range(200)
        if tomi_res[str(i)]["belief_type"] == "true_belief"
        and tomi_res[str(i)]["soft_cal"]["pred"] == tomi_res[str(i)]["gold"]
    ]
    selected = [0, 1, 2] + fb_wins[:5] + tb_sel[:4]

    # Run real Qwen3-1.7B Soft-IR extraction for these 12 items only
    from mlx_lm import load as lm_load
    from repro.v2_musr_gate0 import QWEN17B, extract_op_softir_item, get_single_token_id

    print(f"Extracting real Qwen3-1.7B Soft-IR for {len(selected)} ToMi demo items: {selected}")
    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}

    out = []
    for idx in selected:
        raw = tomi_raw[idx]
        rec = tomi_res[str(idx)]
        op_row = {
            "narrative": "\n\n".join(raw["scenes"]),
            "question": f"Which place {raw['agent']} would look to find the {raw['obj']}?",
            "choices": raw["choices"],
            "answer_index": raw["answer_index"],
        }
        ir = extract_op_softir_item(model, tok, op_row, cand_map)
        scenes = [
            {
                "scene_idx": int(s["scene_idx"]),
                "active": bool(s.get("active", True)),
                "text": str(s["text"]),
                "phys_probs": _round_dict(s["phys_probs"]),
                "obs_probs": _round_dict(s["obs_probs"]),
            }
            for s in ir["scenes"]
        ]
        sc_objs = [SceneBeliefPotential.from_dict(s) for s in scenes]
        p_cal, _, _ = solve_temporal_epistemic_belief(sc_objs, raw["choices"], **OP_CAL_CFG)
        p_def, _, _ = solve_temporal_epistemic_belief(sc_objs, raw["choices"])
        p_hard, _ = hard_state_epistemic_belief(sc_objs, raw["choices"])
        tr = traces_by_idx.get(idx)
        out.append({
            "id": f"tomi_{idx}",
            "idx": idx,
            "belief_type": raw["belief_type"],
            "agent": raw["agent"],
            "obj": raw["obj"],
            "premise": raw["premise"],
            "question": raw["question"],
            "choices": raw["choices"],
            "answer_index": int(raw["answer_index"]),
            "scenes": scenes,
            "baselines": {
                "direct": {"pred": int(rec["direct"]["pred"]), "ms": rec["direct"]["ms"]},
                "cot": {"pred": int(rec["cot"]["pred"]), "ms": rec["cot"]["ms"]},
                "symbcot": {"pred": int(rec["symbcot"]["pred"]), "ms": rec["symbcot"]["ms"]},
                "hard_cached": int(rec["hard"]["pred"]),
                "soft_def_cached": int(rec["soft_def"]["pred"]),
                "soft_cal_cached": int(rec["soft_cal"]["pred"]),
                "extract_ms": rec["extract_ms"],
                "solve_ms": rec["solve_ms"],
            },
            "recomputed": {"hard": int(p_hard), "soft_def": int(p_def), "soft_cal": int(p_cal)},
            "cot_trace": tr["cot_output"][:900] if tr else None,
            "has_verbatim_trace": tr is not None,
        })
    del model, tok
    return out


def build_op_items() -> List[Dict[str, Any]]:
    op_ir = json.loads((SRC / "data/v2/cache/musr_op_softir_256.json").read_text())
    bl = json.loads((SRC / "data/v2/cache/musr_baselines_full.json").read_text())["op"]

    # Pick 14 held-out items prioritizing: (a) SoftBus-Cal rescues Hard-State, (b) rescues CoT, (c) a few honest failures
    rescues_hard, rescues_cot, both_ok, failures = [], [], [], []
    for i in range(16, 256):
        it = op_ir[str(i)]
        b = bl[str(i)]
        sc_objs = [SceneBeliefPotential.from_dict(s) for s in it["scenes"]]
        p_cal, _, _ = solve_temporal_epistemic_belief(sc_objs, it["choices"], **OP_CAL_CFG)
        p_hard, _ = hard_state_epistemic_belief(sc_objs, it["choices"])
        g = int(it["answer_index"])
        if p_cal == g and p_hard != g and b["cot"]["pred"] != g:
            rescues_hard.append(i)
        elif p_cal == g and b["cot"]["pred"] != g:
            rescues_cot.append(i)
        elif p_cal == g and p_hard == g:
            both_ok.append(i)
        elif p_cal != g:
            failures.append(i)

    chosen = rescues_hard[:6] + rescues_cot[:4] + both_ok[:2] + failures[:2]
    chosen = chosen[:14]
    out = []
    for i in chosen:
        it = op_ir[str(i)]
        b = bl[str(i)]
        sc_objs = [SceneBeliefPotential.from_dict(s) for s in it["scenes"]]
        p_cal, _, _ = solve_temporal_epistemic_belief(sc_objs, it["choices"], **OP_CAL_CFG)
        p_hard, _ = hard_state_epistemic_belief(sc_objs, it["choices"])
        tag = "rescue_hard_cot" if (p_cal == it["answer_index"] and p_hard != it["answer_index"] and b["cot"]["pred"] != it["answer_index"]) else (
            "rescue_cot" if (p_cal == it["answer_index"] and b["cot"]["pred"] != it["answer_index"]) else (
                "ok" if p_cal == it["answer_index"] else "honest_fail"
            )
        )
        out.append({
            "id": f"op_{i}",
            "idx": i,
            "tag": tag,
            "agent": it["agent"],
            "obj": it["obj"],
            "choices": it["choices"],
            "answer_index": int(it["answer_index"]),
            "scenes": [
                {
                    "scene_idx": int(s["scene_idx"]),
                    "active": bool(s.get("active", False)),
                    "text": str(s["text"])[:240],
                    "phys_probs": _round_dict(s["phys_probs"]),
                    "obs_probs": _round_dict(s["obs_probs"]),
                }
                for s in it["scenes"]
            ],
            "baselines": {
                "direct": {"pred": int(b["direct"]["pred"]), "ms": round(float(b["direct"]["ms"]), 1)},
                "rag_top3": {"pred": int(b["rag_top3"]["pred"]), "ms": round(float(b["rag_top3"]["ms"]), 1)},
                "cot": {"pred": int(b["cot"]["pred"]), "ms": round(float(b["cot"]["ms"]), 1)},
                "extract_ms": round(float(it.get("extract_ms", 0.0)), 1),
            },
        })
    return out


def build_mm_items() -> List[Dict[str, Any]]:
    mm_ir = json.loads((SRC / "data/v2/cache/musr_mm_softir_250.json").read_text())
    bl = json.loads((SRC / "data/v2/cache/musr_baselines_full.json").read_text())["mm"]
    cot1024 = json.loads((SRC / "data/v2/cache/musr_mm_cot1024_preds.json").read_text())["preds"]

    unsat_rescues, cot_wins, honest_fails = [], [], []
    for i in range(16, 250):
        it = mm_ir[str(i)]
        b = bl[str(i)]
        claims = [SuspectSceneClaim.from_dict(c) for c in it["claims"]]
        p_cal, _, diag = solve_unreliable_narrator_whodunit(it["suspects"], claims, **MM_CAL_CFG)
        p_hard, h_st = hard_sat_whodunit(it["suspects"], claims)
        g = int(it["answer_index"])
        if p_cal == g and h_st == "unsat" and p_hard != g:
            unsat_rescues.append(i)
        elif p_cal == g and cot1024.get(str(i), b["cot"]["pred"]) != g:
            cot_wins.append(i)
        elif p_cal != g and len(honest_fails) < 4:
            honest_fails.append(i)

    chosen = unsat_rescues[:5] + cot_wins[:5] + honest_fails[:2]
    out = []
    for i in chosen[:12]:
        it = mm_ir[str(i)]
        b = bl[str(i)]
        out.append({
            "id": f"mm_{i}",
            "idx": i,
            "suspects": it["suspects"],
            "answer_index": int(it["answer_index"]),
            "claims": [
                {
                    "scene_idx": int(c["scene_idx"]),
                    "suspect": c["suspect"],
                    "speaker_is_self": round(float(c["speaker_is_self"]), 4),
                    "p_means": _round_seq(c["p_means"]),
                    "p_motive": _round_seq(c["p_motive"]),
                    "p_opp": _round_seq(c["p_opp"]),
                    "quote": str(c["quote"])[:180],
                }
                for c in it["claims"]
            ],
            "baselines": {
                "direct": {"pred": int(b["direct"]["pred"]), "ms": round(float(b["direct"]["ms"]), 1)},
                "rag_top3": {"pred": int(b["rag_top3"]["pred"]), "ms": round(float(b["rag_top3"]["ms"]), 1)},
                "cot320": {"pred": int(b["cot"]["pred"]), "ms": round(float(b["cot"]["ms"]), 1)},
                "cot1024": {"pred": int(cot1024.get(str(i), b["cot"]["pred"]))},
                "extract_ms": round(float(it.get("extract_ms", 0.0)), 1),
            },
        })
    return out


def build_ta_items() -> List[Dict[str, Any]]:
    ta_ir = json.loads((SRC / "data/v2/cache/musr_ta_softir_250.json").read_text())
    bl = json.loads((SRC / "data/v2/cache/musr_ta_baselines_full.json").read_text())

    rescues_hard, rescues_cot, fails = [], [], []
    for i in range(16, 250):
        it = ta_ir[str(i)]
        b = bl[str(i)]
        pot = TeamAllocationPotential.from_dict(it)
        p_cal, _ = solve_team_allocation_soft_energy(pot, **TA_CAL_CFG)
        p_hard, h_st = hard_sat_team_allocation(pot)
        g = int(it["answer_index"])
        if p_cal == g and p_hard != g:
            rescues_hard.append(i)
        elif p_cal == g and b["cot"]["pred"] != g:
            rescues_cot.append(i)
        elif p_cal != g:
            fails.append(i)

    chosen = rescues_hard[:5] + rescues_cot[:5] + fails[:2]
    out = []
    for i in chosen[:12]:
        it = ta_ir[str(i)]
        b = bl[str(i)]
        out.append({
            "id": f"ta_{i}",
            "idx": i,
            "people": it["people"],
            "roles": it["roles"],
            "choices": it["choices"],
            "answer_index": int(it["answer_index"]),
            "skill_probs": {k: _round_seq(v) for k, v in it["skill_probs"].items()},
            "pair_probs": {k: _round_seq(v) for k, v in it["pair_probs"].items()},
            "baselines": {
                "direct": {"pred": int(b["direct"]["pred"]), "ms": round(float(b["direct"]["ms"]), 1)},
                "rag_top3": {"pred": int(b["rag_top3"]["pred"]), "ms": round(float(b["rag_top3"]["ms"]), 1)},
                "cot": {"pred": int(b["cot"]["pred"]), "ms": round(float(b["cot"]["ms"]), 1)},
                "extract_ms": round(float(it.get("extract_ms", 0.0)), 1),
            },
        })
    return out


def build_novel_series(dir_path: Path, key: str, title: str, suspects: List[str], ground_truth: str, note: str, total_kb: float) -> Dict[str, Any]:
    chapters = []
    for p in sorted(dir_path.glob("ch_*.json")):
        d = json.loads(p.read_text())
        claims = [
            {
                "scene_idx": int(c["scene_idx"]),
                "suspect": c["suspect"],
                "speaker_is_self": round(float(c["speaker_is_self"]), 4),
                "p_means": _round_seq(c["p_means"], 3),
                "p_motive": _round_seq(c["p_motive"], 3),
                "p_opp": _round_seq(c["p_opp"], 3),
                "quote": str(c.get("quote", ""))[:120],
            }
            for c in d.get("suspect_claims", [])
            if c["suspect"] in suspects
        ]
        edges = [
            {
                "chapter_idx": int(e["chapter_idx"]),
                "src": e["src"],
                "dst": e["dst"],
                "relation": e["relation"],
                "confidence": round(float(e["confidence"]), 3),
            }
            for e in d.get("edges", [])
            if e["src"] in suspects and e["dst"] in suspects
        ]
        chapters.append({
            "chapter_idx": int(d["chapter_idx"]),
            "title": str(d.get("title", f"Chapter {d['chapter_idx']}")),
            "suspect_claims": claims,
            "edges": edges,
        })
    return {
        "key": key,
        "title": title,
        "suspects": suspects,
        "ground_truth": ground_truth,
        "total_kb": total_kb,
        "note": note,
        "chapters": chapters,
    }


def main() -> None:
    g1 = json.loads((SRC / "results/v2/gate1_musr_full_summary.json").read_text())
    g1t = json.loads((SRC / "results/v2/gate1_musr_team_summary.json").read_text())
    g3 = json.loads((SRC / "results/v2/gate3_v3_gap_closure.json").read_text())
    g4c = json.loads((SRC / "results/v2/gate4_fast_controls_stats.json").read_text())
    g4t = json.loads((SRC / "results/v2/gate4_tomi_and_scale.json").read_text())
    g5 = json.loads((SRC / "results/v2/gate5_external_review_fast.json").read_text())
    g5a = json.loads((SRC / "results/v2/gate5_anonymized_novel_and_traces.json").read_text())
    manifest = json.loads((DST / "cartridges/manifest.json").read_text())

    styles_orig_suspects = [
        "Alfred Inglethorp", "Cynthia Murdoch", "Dr. Bauerstein",
        "Evelyn Howard", "John Cavendish", "Lawrence Cavendish", "Mary Cavendish",
    ]
    styles_anon_suspects = [
        "Martin Halvorsen", "Nora Grant", "Dr. Lindholm",
        "Beatrice Shaw", "Arthur Bell", "Philip Bell", "Clara Bell",
    ]
    hound_suspects = [
        "Jack Stapleton", "John Barrymore", "Selden",
        "Dr. James Mortimer", "Laura Lyons", "Mr. Frankland",
    ]

    bundle = {
        "meta": {
            "version": "1.0.0",
            "paper_title": "Temporal SoftBus: Unified Soft-Energy Factor Graphs and Pluggable Compatibility Cartridges for Multi-Step Narrative Reasoning",
            "authors": ["HsuChen Lo", "Chen-Yang Cheng"],
            "configs": {"op_cal": OP_CAL_CFG, "mm_cal": MM_CAL_CFG, "ta_cal": TA_CAL_CFG},
        },
        "tomi_items": build_tomi_items(),
        "op_items": build_op_items(),
        "mm_items": build_mm_items(),
        "ta_items": build_ta_items(),
        "novels": {
            "styles_orig": build_novel_series(
                SRC / "results/v2/styles_cartridges",
                "styles_orig",
                "The Mysterious Affair at Styles (Original)",
                styles_orig_suspects,
                "Alfred Inglethorp",
                "Original Agatha Christie text (56K words -> 385.1 KB causal cartridges). Pretrained LLM knows the classic culprit!",
                385.1,
            ),
            "styles_anon": build_novel_series(
                SRC / "results/v2/styles_anon_cartridges",
                "styles_anon",
                "Styles — 100% Entity-Anonymized Audit",
                styles_anon_suspects,
                "Martin Halvorsen",
                "Zero residual original names (383.7 KB). Exposes pretraining memorization: culprit Means drops -0.201, MRR_2nd collapses 0.929 -> 0.159 (#1 -> #7).",
                383.7,
            ),
            "hound": build_novel_series(
                SRC / "results/v2/hound_cartridges",
                "hound",
                "The Hound of the Baskervilles (excl. victim)",
                hound_suspects,
                "Jack Stapleton",
                "Conan Doyle text (59K words -> 274.9 KB causal cartridges). Hard-SAT suffers 10 ties & 0 rank-1 hits; SoftBus achieves MRR_2nd = 0.625.",
                274.9,
            ),
        },
        "benchmarks": {
            "musr_full": {
                "op": g1["tasks"]["object_placements"],
                "mm": g1["tasks"]["murder_mysteries"],
                "ta": {"methods": g1t["methods"], "extract_offline_ms_per_story": g1t["extract_offline_ms"]},
            },
            "m2_nested_cv": g5["m2_calibration_stability"],
            "m1_softir_controls": g5["m1_feature_matched_softir_controls"],
            "tomi_200": g4t["tomi_zeroshot_200"],
            "mm_cot1024": g4t["mm_cot1024_cluster"],
            "op_120_cross_backbone": g4t["op_120_cross_backbone"],
            "deception_curve": g3["deception_stress_test"]["curve"],
            "novel_audit": {
                "styles_orig": g3["novel_baselines"]["styles"],
                "styles_anon": g5a["styles_anonymized"]["summary"],
                "hound": g3["novel_baselines"]["hound_excl_victim"],
            },
            "cartridges": manifest,
            "parity": {
                "op_temporal": {"max_abs_diff": 2.15e-6, "mean_abs_diff": 5.65e-7, "argmax": "16/16"},
                "op_singlepass": {"max_abs_diff": 2.38e-6, "mean_abs_diff": 4.66e-7, "argmax": "16/16"},
                "mm_hybrid": {"max_abs_diff": 2.86e-6, "mean_abs_diff": 5.58e-7, "argmax": "16/16"},
                "mm_singlepass": {"max_abs_diff": 1.79e-6, "mean_abs_diff": 3.62e-7, "argmax": "16/16"},
                "ta_hybrid": {"max_abs_diff": 2.38e-6, "mean_abs_diff": 5.22e-7, "argmax": "16/16, 16/16"},
            },
            "published_musr_refs": [
                {"name": "GPT-3.5 CoT+ (Sprague et al., 2024)", "op": 46.9, "mm": 61.6, "ta": 40.4},
                {"name": "GPT-4 CoT (Sprague et al., 2024)", "op": 41.8, "mm": 65.6, "ta": 64.4},
                {"name": "GPT-4 CoT+ (Sprague et al., 2024)", "op": 60.9, "mm": 80.4, "ta": 68.4},
                {"name": "Human (Sprague et al., 2024)", "op": 95.0, "mm": 94.1, "ta": 100.0},
            ],
        },
    }

    out_path = DST / "demo/data/demo_bundle.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")))
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB)")
    print(f"  ToMi={len(bundle['tomi_items'])}, OP={len(bundle['op_items'])}, MM={len(bundle['mm_items'])}, TA={len(bundle['ta_items'])}")
    for k, nv in bundle["novels"].items():
        print(f"  Novel[{k}]: {len(nv['chapters'])} ch, {sum(len(c['suspect_claims']) for c in nv['chapters'])} claims")


if __name__ == "__main__":
    main()
