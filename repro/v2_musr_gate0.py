#!/usr/bin/env python3
"""Gate 0 Benchmark: Temporal SoftBus (v2) vs Direct / CoT / RAG / Hard-SAT on TAUR-Lab/MuSR.

Uses frozen local Qwen3-1.7B + Qwen3-Embedding-0.6B with story-aligned zero-leakage split:
  - dev  = rows 0..15  (n=16; 4 full OP stories, 8 paired MM stories)
  - test = rows 16..75 (n=60; 15 full OP stories, 30 paired MM stories)

Supports:
  --dry-run   : Print token-ID checks, chat-template check, and 1-item Soft-IR extraction tables
  --run-all   : Extract & cache Soft-IR (rows 0..75), run baselines (test=16..75), evaluate & save JSON
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

import os
DATA_DIR = Path(os.environ.get("TEMPORAL_SOFTBUS_DATA_DIR", str(REPO_ROOT / "data" / "v2")))
MUSR_DIR = DATA_DIR / "musr"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = REPO_ROOT / "data" / "results"

_MDL_DIR = os.environ.get("TEMPORAL_SOFTBUS_MODEL_DIR", "")
QWEN17B = os.environ.get("QWEN17B_MODEL", f"{_MDL_DIR}/Qwen3-1.7B" if _MDL_DIR else "Qwen/Qwen3-1.7B")
EMB06B = os.environ.get("EMB06B_MODEL", f"{_MDL_DIR}/Qwen3-Embedding-0.6B" if _MDL_DIR else "Qwen/Qwen3-Embedding-0.6B")

DEV_SLICE = range(0, 16)    # n=16, story-aligned
TEST_SLICE = range(16, 76)  # n=60, story-aligned
ALL_SLICE = range(0, 76)    # n=76

LETTERS = ["A", "B", "C", "D", "E", "F"]
OP_Q_PAT = re.compile(
    r"place\s+(.+?)\s+would look to find\s+(?:the\s+)?(.+?)(?:\s+given the story|\s*\?|$)",
    re.I,
)


# ---------------------------------------------------------------------------
# Pure-Python statistics: exact two-sided McNemar & bootstrap 95% CI
# ---------------------------------------------------------------------------

def exact_mcnemar_p(pred_a: Sequence[int], pred_b: Sequence[int], gold: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar test comparing correctness of A vs B."""
    assert len(pred_a) == len(pred_b) == len(gold)
    b = sum(1 for a, bb, g in zip(pred_a, pred_b, gold) if (a == g) and (bb != g))  # A right, B wrong
    c = sum(1 for a, bb, g in zip(pred_a, pred_b, gold) if (a != g) and (bb == g))  # A wrong, B right
    n = b + c
    if n == 0:
        return {"b_a_win": b, "c_b_win": c, "p_two_sided": 1.0}
    k = min(b, c)
    # Exact binomial tail probability P(X <= k) for X ~ Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    p = min(1.0, 2.0 * tail)
    return {"b_a_win": b, "c_b_win": c, "p_two_sided": float(p)}


def bootstrap_ci(correct: Sequence[int], B: int = 10_000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(correct, dtype=np.float64)
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return mean, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Model helpers & single-token logit probe
# ---------------------------------------------------------------------------

def load_musr_rows(fname: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with (MUSR_DIR / fname).open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "narrative": r["narrative"].strip(),
                    "question": r["question"].strip(),
                    "choices": [str(x) for x in ast.literal_eval(r["choices"])],
                    "answer_index": int(r["answer_index"]),
                    "answer_choice": str(r["answer_choice"]),
                }
            )
    return rows


def format_chat_prompt(tok: Any, user_msg: str, sys_msg: str | None = None) -> str:
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": user_msg})
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def get_single_token_id(tok: Any, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single token for {s!r}, got {ids}")
    return int(ids[0])


def next_token_probs(
    model: Any,
    tok: Any,
    prompt: str,
    candidate_strs: Sequence[str],
    cand_ids: Sequence[int] | None = None,
) -> Dict[str, float]:
    """Single forward pass -> exact softmax over candidate single-token IDs."""
    if cand_ids is None:
        cand_ids = [get_single_token_id(tok, s) for s in candidate_strs]
    ids = tok.encode(prompt, add_special_tokens=False)
    logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :]
    sub = mx.array([logits[cid] for cid in cand_ids], dtype=mx.float32)
    probs = mx.softmax(sub)
    mx.eval(probs)
    vals = probs.tolist()
    return {s: float(v) for s, v in zip(candidate_strs, vals)}


def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_mm_scenes(narrative: str, target_words: int = 130) -> List[str]:
    """Group short MM paragraphs into coherent ~130-word scenes preserving order."""
    paras = split_paragraphs(narrative)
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


def parse_op_question(question: str) -> Tuple[str, str]:
    m = OP_Q_PAT.search(question)
    if not m:
        raise ValueError(f"Failed to parse OP question: {question!r}")
    return m.group(1).strip(), m.group(2).strip()


def object_mentioned_in_scene(obj: str, text: str) -> bool:
    """Deterministic presence gate for target object in a paragraph."""
    t_low = text.lower()
    obj_low = obj.lower().strip()
    if obj_low and obj_low in t_low:
        return True
    toks = [w for w in re.findall(r"[a-z]+", obj_low) if len(w) >= 4]
    for w in toks:
        if w in t_low:
            return True
        if w.endswith("s") and len(w) >= 5 and w[:-1] in t_low:
            return True
    return False


def yes_no_prob(
    model: Any,
    tok: Any,
    prompt: str,
    yn_ids: Sequence[int],
) -> float:
    """Return P('Yes') from a binary Yes/No single-token logit softmax."""
    p = next_token_probs(model, tok, prompt, ["No", "Yes"], yn_ids)
    return float(p["Yes"])


def combine_pos_neg_to_ftu(p_pos: float, p_neg: float) -> Tuple[float, float, float]:
    """Map independent binary (P(has), P(lacks)) to normalized (p_F, p_T, p_U)."""
    pp = min(max(float(p_pos), 0.0), 1.0)
    pn = min(max(float(p_neg), 0.0), 1.0)
    p_t = pp * (1.0 - pn)
    p_f = pn * (1.0 - pp)
    p_u = (1.0 - pp) * (1.0 - pn) + pp * pn
    s = p_t + p_f + p_u
    return (p_f / s, p_t / s, p_u / s)


# ---------------------------------------------------------------------------
# Soft-IR Extractors (Factorized Binary Yes/No + Location Probes)
# ---------------------------------------------------------------------------

def extract_op_softir_item(
    model: Any,
    tok: Any,
    row: Dict[str, Any],
    cand_map: Dict[str, int],
) -> Dict[str, Any]:
    agent, obj = parse_op_question(row["question"])
    choices = row["choices"]
    n_c = len(choices)
    opt_letters = LETTERS[:n_c]
    loc_ids = [cand_map[l] for l in opt_letters]
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    opt_block = "\n".join(f"{l}) {c}" for l, c in zip(opt_letters, choices))

    paras = split_paragraphs(row["narrative"])
    sys_yn = "You are a precise narrative state tracker. Answer with ONLY Yes or No."
    sys_loc = "You are a precise narrative state tracker. Output ONLY ONE single capital letter."

    scenes_out: List[Dict[str, Any]] = []
    n_active = 0
    t0 = time.perf_counter()
    for si, para in enumerate(paras):
        # Deterministic Object-Presence Gate (0 LLM calls on filler scenes)
        if not object_mentioned_in_scene(obj, para):
            u_fill = 0.02 / float(n_c)
            phys_probs = {c: u_fill for c in choices}
            phys_probs["NONE"] = 0.98
            obs_probs = {c: u_fill for c in choices}
            obs_probs["NONE"] = 0.98
            scenes_out.append(
                {
                    "scene_idx": si,
                    "active": False,
                    "text": para[:280],
                    "phys_probs": phys_probs,
                    "obs_probs": obs_probs,
                }
            )
            continue

        n_active += 1
        # Probe 1a: Physical placement / move existence (Yes/No)
        u_phys_yn = (
            f"Scene:\n{para}\n\n"
            f"Question: In this scene, is the {obj} explicitly located at, kept at, placed onto, "
            f"or moved to a specific location?\nAnswer Yes or No:"
        )
        p_phys_yes = yes_no_prob(model, tok, format_chat_prompt(tok, u_phys_yn, sys_yn), yn_ids)

        # Probe 1b: Which location (NO Z option)
        u_phys_loc = (
            f"Scene:\n{para}\n\n"
            f"Question: In this scene, which location is the {obj} located at, kept at, placed onto, or moved to?\n"
            f"{opt_block}\nOutput ONLY the single capital letter:"
        )
        p_phys_loc_raw = next_token_probs(model, tok, format_chat_prompt(tok, u_phys_loc, sys_loc), opt_letters, loc_ids)
        phys_probs = {choices[i]: p_phys_yes * p_phys_loc_raw[opt_letters[i]] for i in range(n_c)}
        phys_probs["NONE"] = 1.0 - p_phys_yes

        # Probe 2a: Agent observation / awareness existence (Yes/No)
        u_obs_yn = (
            f"Scene:\n{para}\n\n"
            f"Question: In this scene, does {agent} directly place, touch, see, glimpse, watch, "
            f"or share awareness of the {obj}'s location? "
            f"Answer No if {agent} is absent, distracted, blocked from view, or unaware of what happened to the {obj}.\n"
            f"Answer Yes or No:"
        )
        p_obs_yes = yes_no_prob(model, tok, format_chat_prompt(tok, u_obs_yn, sys_yn), yn_ids)

        # Probe 2b: Where agent observes it (reuse p_phys_loc_raw if p_obs_yes < 0.05)
        if p_obs_yes >= 0.05:
            u_obs_loc = (
                f"Scene:\n{para}\n\n"
                f"Question: In this scene, at which location does {agent} place, see, glimpse, or know the {obj} to be?\n"
                f"{opt_block}\nOutput ONLY the single capital letter:"
            )
            p_obs_loc_raw = next_token_probs(model, tok, format_chat_prompt(tok, u_obs_loc, sys_loc), opt_letters, loc_ids)
        else:
            p_obs_loc_raw = p_phys_loc_raw

        obs_probs = {choices[i]: p_obs_yes * p_obs_loc_raw[opt_letters[i]] for i in range(n_c)}
        obs_probs["NONE"] = 1.0 - p_obs_yes

        scenes_out.append(
            {
                "scene_idx": si,
                "active": True,
                "p_phys_yes": round(p_phys_yes, 4),
                "p_obs_yes": round(p_obs_yes, 4),
                "text": para[:280],
                "phys_probs": phys_probs,
                "obs_probs": obs_probs,
            }
        )
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "agent": agent,
        "obj": obj,
        "choices": choices,
        "answer_index": row["answer_index"],
        "n_scenes": len(scenes_out),
        "n_active_scenes": n_active,
        "extract_ms": elapsed_ms,
        "scenes": scenes_out,
    }


def next_token_logits(
    model: Any,
    tok: Any,
    prompt: str,
    candidate_strs: Sequence[str],
    cand_ids: Sequence[int],
) -> np.ndarray:
    """Single forward pass -> raw float32 logits for candidate single-token IDs."""
    ids = tok.encode(prompt, add_special_tokens=False)
    logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :]
    sub = mx.array([logits[cid] for cid in cand_ids], dtype=mx.float32)
    mx.eval(sub)
    return np.array(sub.tolist(), dtype=np.float32)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits)
    ex = np.exp(x)
    return ex / np.sum(ex)


MM_ATTR_SPECS: List[Tuple[str, str, str]] = [
    (
        "means",
        "the MEANS (weapon, skill, access, or knowledge) to commit the murder",
        "means",
    ),
    (
        "motive",
        "a MOTIVE (jealousy, grudge, conflict, argument, money, fear, or secret) to murder the victim",
        "a motive",
    ),
    (
        "opp",
        "the OPPORTUNITY (presence near the crime scene or lacking a solid alibi)",
        "opportunity",
    ),
]


def _make_mm_abc_prompt(passage: str, suspect: str, attr_desc: str, attr_short: str) -> str:
    return (
        f"Passage:\n{passage}\n\n"
        f"Question: Based ONLY on this passage, how does it affect the case that {suspect} had {attr_desc}?\n"
        f"A) Clearly SUPPORTS that {suspect} HAD {attr_short} (concrete evidence in this passage)\n"
        f"B) Clearly CONTRADICTS or EXONERATES {suspect} on {attr_short} (alibi, inability, good relationship, or explicit lack)\n"
        f"C) NEITHER / NOT CLEARLY ESTABLISHED in this passage\n"
        f"Output ONLY the single capital letter (A, B, or C):"
    )


def compute_null_ab_shifts(
    model: Any,
    tok: Any,
    cand_map: Dict[str, int],
) -> Dict[str, float]:
    """Zero-leakage symmetric null-passage A/B logit centering (leaves C untouched)."""
    sys_abc = "You are a careful detective evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    null_passage = "The detective sipped coffee and looked out the window at the quiet street."
    shifts: Dict[str, float] = {}
    for key, attr_desc, attr_short in MM_ATTR_SPECS:
        u = _make_mm_abc_prompt(null_passage, "Alex", attr_desc, attr_short)
        lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_abc), ["A", "B", "C"], abc_ids)
        shifts[key] = float(0.5 * (lg[0] - lg[1]))
    return shifts


def extract_mm_softir_item(
    model: Any,
    tok: Any,
    row: Dict[str, Any],
    cand_map: Dict[str, int],
    ab_shifts: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    suspects = row["choices"]
    scenes = chunk_mm_scenes(row["narrative"], target_words=130)
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    sys_yn = "You are a careful detective evidence extractor. Answer with ONLY Yes or No."
    sys_abc = "You are a careful detective evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    shifts = ab_shifts or {"means": 0.0, "motive": 0.0, "opp": 0.0}

    claims_out: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for si, sc in enumerate(scenes):
        for sus in suspects:
            if not re.search(rf"\b{re.escape(sus)}\b", sc, flags=re.I):
                continue

            # Probe 1: Self-testimony vs objective/forensic/witness evidence
            u_self = (
                f"Passage:\n{sc}\n\n"
                f"Question: Is the evidence about {sus} in this passage mainly {sus}'s own spoken claim, "
                f"excuse, or denial (Yes), rather than objective facts, forensics, the detective's observation, "
                f"or third-party witnesses (No)?\nAnswer Yes or No:"
            )
            speaker_is_self = yes_no_prob(model, tok, format_chat_prompt(tok, u_self, sys_yn), yn_ids)

            # Balanced 3-way A/B/C probes with symmetric null-passage A/B centering
            # Map: A -> p_T (supports guilt), B -> p_F (contradicts/exonerates), C -> p_U (neutral)
            triples: Dict[str, List[float]] = {}
            for key, attr_desc, attr_short in MM_ATTR_SPECS:
                u = _make_mm_abc_prompt(sc, sus, attr_desc, attr_short)
                lg = next_token_logits(model, tok, format_chat_prompt(tok, u, sys_abc), ["A", "B", "C"], abc_ids)
                sh = float(shifts.get(key, 0.0))
                lg_cal = np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32)
                probs = _softmax_np(lg_cal)
                p_t, p_f, p_u = float(probs[0]), float(probs[1]), float(probs[2])
                triples[key] = [p_f, p_t, p_u]

            claims_out.append(
                {
                    "scene_idx": si,
                    "suspect": sus,
                    "speaker_is_self": speaker_is_self,
                    "p_means": triples["means"],
                    "p_motive": triples["motive"],
                    "p_opp": triples["opp"],
                    "quote": sc[:260],
                }
            )
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "suspects": suspects,
        "answer_index": row["answer_index"],
        "n_scenes": len(scenes),
        "n_claims": len(claims_out),
        "extract_ms": elapsed_ms,
        "claims": claims_out,
    }


# ---------------------------------------------------------------------------
# Baseline runners: Direct, CoT, RAG Top-3
# ---------------------------------------------------------------------------

def make_mc_prompt(context: str, question: str, choices: Sequence[str], cot: bool = False) -> str:
    opt_letters = LETTERS[: len(choices)]
    opt_block = "\n".join(f"{l}) {c}" for l, c in zip(opt_letters, choices))
    if cot:
        return (
            f"Story:\n{context}\n\n"
            f"Question: {question}\n"
            f"Choices:\n{opt_block}\n\n"
            f"Think step by step concisely, then end your response with exactly 'Answer: X' where X is the single letter."
        )
    return (
        f"Story:\n{context}\n\n"
        f"Question: {question}\n"
        f"Choices:\n{opt_block}\n\n"
        f"Respond with ONLY the single letter of the correct choice."
    )


def parse_mc_answer(text: str, n_choices: int) -> int | None:
    valid = set(LETTERS[:n_choices])
    # Prefer explicit "Answer: X" near end
    matches = re.findall(r"Answer\s*[:\-]\s*\**([A-F])\**", text, flags=re.I)
    for m in reversed(matches):
        u = m.upper()
        if u in valid:
            return LETTERS.index(u)
    # Fallback: final standalone option letter
    m2 = re.findall(r"\b([A-F])\b", text[-80:])
    for m in reversed(m2):
        if m in valid:
            return LETTERS.index(m)
    return None


def retrieve_top_k_paragraphs(
    rows_map: Dict[str, List[Dict[str, Any]]],
    indices: Sequence[int],
    k: int = 3,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load Qwen3-Embedding-0.6B cleanly (matching exp_gate7a) and retrieve Top-k paragraphs."""
    from mlx_lm.models.qwen3 import Model as Qwen3Model, ModelArgs as Qwen3Args
    from transformers import AutoTokenizer

    print("=== Loading Qwen3-Embedding-0.6B for RAG Top-3 retrieval ===", flush=True)
    cfg = json.load((Path(EMB06B) / "config.json").open())
    wrapper = Qwen3Model(Qwen3Args.from_dict(cfg))
    emb_bb = wrapper.model
    emb_bb.load_weights(list(mx.load(str(Path(EMB06B) / "model.safetensors")).items()), strict=True)
    emb_tok = AutoTokenizer.from_pretrained(EMB06B)

    def encode_one(text: str) -> np.ndarray:
        ids = mx.array([emb_tok.encode(text)[:384]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :].astype(mx.float32)
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(h)
        return np.array(h[0], dtype=np.float32)

    out: Dict[str, Dict[str, Dict[str, Any]]] = {"op": {}, "mm": {}}
    for task, rows in rows_map.items():
        # Cache paragraph embeddings per unique narrative so shared stories aren't re-encoded
        para_cache: Dict[str, Tuple[List[str], np.ndarray]] = {}
        for idx in indices:
            row = rows[idx]
            t0 = time.perf_counter()
            nar = row["narrative"]
            if nar not in para_cache:
                paras = split_paragraphs(nar)
                vecs = np.stack([encode_one(p) for p in paras], axis=0)
                para_cache[nar] = (paras, vecs)
            paras, vecs = para_cache[nar]
            q_str = f"{row['question']} Options: {', '.join(row['choices'])}"
            qv = encode_one(q_str)
            sims = vecs @ qv
            top_ids = sorted(np.argsort(-sims)[:k].tolist())
            ctx = "\n\n".join(paras[j] for j in top_ids)
            ret_ms = 1000.0 * (time.perf_counter() - t0)
            out[task][str(idx)] = {"context": ctx, "top_para_idxs": top_ids, "retrieval_ms": ret_ms}
        print(f"  [RAG] Retrieved top-{k} for {task}: {len(indices)} items", flush=True)

    del wrapper, emb_bb, emb_tok
    mx.clear_cache()
    gc.collect()
    return out


# ---------------------------------------------------------------------------
# Solver evaluation & Dev-only calibration
# ---------------------------------------------------------------------------

def eval_op_items(
    items: Sequence[Dict[str, Any]],
    **solver_kwargs: Any,
) -> Tuple[List[int], List[int], float]:
    preds: List[int] = []
    golds: List[int] = []
    t0 = time.perf_counter()
    for it in items:
        scenes = [SceneBeliefPotential.from_dict(s) for s in it["scenes"]]
        p, _, _ = solve_temporal_epistemic_belief(scenes, it["choices"], **solver_kwargs)
        preds.append(p)
        golds.append(it["answer_index"])
    ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)
    return preds, golds, ms


def eval_mm_items(
    items: Sequence[Dict[str, Any]],
    **solver_kwargs: Any,
) -> Tuple[List[int], List[int], float]:
    preds: List[int] = []
    golds: List[int] = []
    t0 = time.perf_counter()
    for it in items:
        claims = [SuspectSceneClaim.from_dict(c) for c in it["claims"]]
        p, _, _ = solve_unreliable_narrator_whodunit(it["suspects"], claims, **solver_kwargs)
        preds.append(p)
        golds.append(it["answer_index"])
    ms = 1000.0 * (time.perf_counter() - t0) / max(len(items), 1)
    return preds, golds, ms


def calibrate_op_on_dev(dev_items: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, float], int]:
    best_acc = -1
    best_cfg: Dict[str, float] = {}
    for lam_init in (0.5, 1.5, 3.0):
        for lam_phys in (0.5, 1.5, 3.0):
            for obs_bias in (-0.5, 0.0, 0.5, 1.0):
                for move_bias in (-0.5, 0.0, 0.5):
                    preds, golds, _ = eval_op_items(
                        dev_items,
                        lam_move=0.2,
                        lam_obs=0.2,
                        lam_phys=lam_phys,
                        lam_init=lam_init,
                        obs_bias=obs_bias,
                        move_bias=move_bias,
                    )
                    acc = sum(int(p == g) for p, g in zip(preds, golds))
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = {
                            "lam_move": 0.2,
                            "lam_obs": 0.2,
                            "lam_phys": lam_phys,
                            "lam_init": lam_init,
                            "obs_bias": obs_bias,
                            "move_bias": move_bias,
                        }
    return best_cfg, best_acc


def calibrate_mm_on_dev(dev_items: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, float], int]:
    best_acc = -1
    best_cfg: Dict[str, float] = {}
    for lam_lie_g in (0.5, 1.5, 5.0, 100.0):
        for lam_lie_i in (2.0, 5.0, 100.0):
            for lam_uniq in (2.0, 10.0, 1e6):
                for self_disc in (0.5, 1.0):
                    preds, golds, _ = eval_mm_items(
                        dev_items,
                        lam_lie_guilty=lam_lie_g,
                        lam_lie_innocent=lam_lie_i,
                        lam_uniq=lam_uniq,
                        self_discount_weight=self_disc,
                    )
                    acc = sum(int(p == g) for p, g in zip(preds, golds))
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = {
                            "lam_lie_guilty": lam_lie_g,
                            "lam_lie_innocent": lam_lie_i,
                            "lam_uniq": lam_uniq,
                            "self_discount_weight": self_disc,
                        }
    return best_cfg, best_acc


def summarize_method(
    name: str,
    preds: Sequence[int],
    golds: Sequence[int],
    mean_ms: float,
    ref_preds: Sequence[int] | None = None,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    corr = [int(p == g) for p, g in zip(preds, golds)]
    acc, lo, hi = bootstrap_ci(corr)
    entry: Dict[str, Any] = {
        "name": name,
        "n": len(golds),
        "correct": int(sum(corr)),
        "accuracy": round(acc, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "mean_ms": round(mean_ms, 2),
    }
    if ref_preds is not None:
        entry["mcnemar_vs_softbus_cal"] = exact_mcnemar_p(ref_preds, preds, golds)
    if extra:
        entry.update(extra)
    return entry


def load_or_init_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")

    # Verify regex parsing across all 76 OP items
    for i in ALL_SLICE:
        parse_op_question(op_rows[i]["question"])
    print(f"[OK] Verified OP question regex on all {len(ALL_SLICE)} items (0 failures)", flush=True)

    if args.dry_run:
        print("=== DRY RUN: Loading Qwen3-1.7B ===", flush=True)
        model, tok = lm_load(QWEN17B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
        print("Single-token IDs:", cand_map, flush=True)
        sample_prompt = format_chat_prompt(tok, "Say Yes.", "Output only Yes or No.")
        print("Chat template tail:", repr(sample_prompt[-60:]), flush=True)
        assert sample_prompt.endswith("<think>\n\n</think>\n\n") or "<think>" not in sample_prompt, (
            f"Unexpected unclosed <think> in prompt: {sample_prompt[-60:]!r}"
        )

        print("\n--- OP[0..3] Soft-IR (all 4 questions on studio story) ---")
        for i in range(4):
            opi = extract_op_softir_item(model, tok, op_rows[i], cand_map)
            sp_idx, sp_e, _ = solve_temporal_epistemic_belief(
                [SceneBeliefPotential.from_dict(s) for s in opi["scenes"]], opi["choices"]
            )
            hp_idx, hc = hard_state_epistemic_belief(
                [SceneBeliefPotential.from_dict(s) for s in opi["scenes"]], opi["choices"]
            )
            ok_s = "OK" if sp_idx == opi["answer_index"] else "WRONG"
            ok_h = "OK" if hp_idx == opi["answer_index"] else "WRONG"
            print(
                f"\n[OP{i}] agent={opi['agent']} obj={opi['obj']} active={opi['n_active_scenes']}/{opi['n_scenes']} "
                f"gold={opi['choices'][opi['answer_index']]} | Soft={opi['choices'][sp_idx]}({ok_s}) "
                f"Hard={opi['choices'][hp_idx]}({ok_h}, conflict={hc}) | {opi['extract_ms']:.0f}ms"
            )
            for sc in opi["scenes"]:
                if not sc["active"]:
                    continue
                pp = {k: round(v, 3) for k, v in sc["phys_probs"].items()}
                op_ = {k: round(v, 3) for k, v in sc["obs_probs"].items()}
                print(f"  S{sc['scene_idx']:02d}* PHYS={pp} | OBS={op_}")
            print(f"  energies={ {k: round(v, 2) for k, v in sp_e.items()} }")

        print("\n--- MM[0..3] Soft-IR (first 2 paired murder mysteries) ---")
        ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
        print("Null-passage A/B logit shifts:", {k: round(v, 4) for k, v in ab_shifts.items()}, flush=True)
        for i in range(4):
            mmi = extract_mm_softir_item(model, tok, mm_rows[i], cand_map, ab_shifts=ab_shifts)
            mp_idx, me, mdiag = solve_unreliable_narrator_whodunit(
                mmi["suspects"], [SuspectSceneClaim.from_dict(c) for c in mmi["claims"]]
            )
            mh_idx, mhs = hard_sat_whodunit(
                mmi["suspects"], [SuspectSceneClaim.from_dict(c) for c in mmi["claims"]]
            )
            ok_s = "OK" if mp_idx == mmi["answer_index"] else "WRONG"
            ok_h = "OK" if mh_idx == mmi["answer_index"] else "WRONG"
            print(
                f"\n[MM{i}] suspects={mmi['suspects']} gold={mmi['suspects'][mmi['answer_index']]} "
                f"| Soft={mmi['suspects'][mp_idx]}({ok_s}) Hard={mmi['suspects'][mh_idx]}({ok_h}, {mhs}) "
                f"r_guilty={mdiag['r_as_guilty']} | {mmi['extract_ms']:.0f}ms"
            )
            for cl in mmi["claims"]:
                print(
                    f"  S{cl['scene_idx']:02d} {cl['suspect']:10s} self={cl['speaker_is_self']:.2f} "
                    f"M={[round(x,2) for x in cl['p_means']]} V={[round(x,2) for x in cl['p_motive']]} O={[round(x,2) for x in cl['p_opp']]}"
                )
            print(f"  energies={ {k: round(v, 2) for k, v in me.items()} }")
        del model, tok
        mx.clear_cache()
        gc.collect()
        return

    if not args.run_all:
        print("Pass --dry-run or --run-all")
        return

    op_cache_path = CACHE_DIR / "musr_op_softir_76.json"
    mm_cache_path = CACHE_DIR / "musr_mm_softir_76.json"
    rag_cache_path = CACHE_DIR / "musr_rag_top3_60.json"
    base_cache_path = CACHE_DIR / "musr_baselines_60.json"

    op_cache = load_or_init_json(op_cache_path)
    mm_cache = load_or_init_json(mm_cache_path)
    rag_cache = load_or_init_json(rag_cache_path)
    base_cache = load_or_init_json(base_cache_path)

    # Step 1: RAG retrieval with Qwen3-Embedding-0.6B (only if not cached)
    if not rag_cache or len(rag_cache.get("op", {})) < len(TEST_SLICE) or len(rag_cache.get("mm", {})) < len(TEST_SLICE):
        rag_cache = retrieve_top_k_paragraphs({"op": op_rows, "mm": mm_rows}, list(TEST_SLICE), k=3)
        save_json(rag_cache_path, rag_cache)

    # Step 2: Load Qwen3-1.7B for Soft-IR extraction + Direct/CoT/RAG baselines
    print("=== Loading Qwen3-1.7B ===", flush=True)
    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
    greedy_sampler = make_sampler(temp=0.0)

    # Extract OP Soft-IR (0..75)
    t_op = time.perf_counter()
    for idx in ALL_SLICE:
        key = str(idx)
        if key not in op_cache:
            op_cache[key] = extract_op_softir_item(model, tok, op_rows[idx], cand_map)
            if (idx + 1) % 10 == 0 or idx == 75:
                save_json(op_cache_path, op_cache)
                print(f"  [OP Soft-IR] {idx + 1}/76 done ({time.perf_counter() - t_op:.1f}s)", flush=True)
    save_json(op_cache_path, op_cache)

    # Compute zero-leakage symmetric null-passage A/B shifts for MM probes
    ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
    print("Null-passage A/B logit shifts:", {k: round(v, 4) for k, v in ab_shifts.items()}, flush=True)

    # Extract MM Soft-IR (0..75)
    t_mm = time.perf_counter()
    for idx in ALL_SLICE:
        key = str(idx)
        if key not in mm_cache:
            mm_cache[key] = extract_mm_softir_item(model, tok, mm_rows[idx], cand_map, ab_shifts=ab_shifts)
            if (idx + 1) % 10 == 0 or idx == 75:
                save_json(mm_cache_path, mm_cache)
                print(f"  [MM Soft-IR] {idx + 1}/76 done ({time.perf_counter() - t_mm:.1f}s)", flush=True)
    save_json(mm_cache_path, mm_cache)

    # Run Direct, CoT, RAG baselines on TEST_SLICE (16..75)
    for task, rows in (("op", op_rows), ("mm", mm_rows)):
        base_cache.setdefault(task, {})
        for idx in TEST_SLICE:
            key = str(idx)
            entry = base_cache[task].get(key, {})
            row = rows[idx]
            opt_letters = LETTERS[: len(row["choices"])]
            cand_ids = [cand_map[l] for l in opt_letters]

            if "direct" not in entry:
                prompt = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=False))
                t0 = time.perf_counter()
                probs = next_token_probs(model, tok, prompt, opt_letters, cand_ids)
                ms = 1000.0 * (time.perf_counter() - t0)
                pred = max(range(len(opt_letters)), key=lambda i: probs[opt_letters[i]])
                entry["direct"] = {"pred": pred, "ms": ms, "probs": probs}

            if "rag_top3" not in entry:
                rinfo = rag_cache[task][key]
                prompt = format_chat_prompt(tok, make_mc_prompt(rinfo["context"], row["question"], row["choices"], cot=False))
                t0 = time.perf_counter()
                probs = next_token_probs(model, tok, prompt, opt_letters, cand_ids)
                ms = rinfo["retrieval_ms"] + 1000.0 * (time.perf_counter() - t0)
                pred = max(range(len(opt_letters)), key=lambda i: probs[opt_letters[i]])
                entry["rag_top3"] = {"pred": pred, "ms": ms, "probs": probs}

            if "cot" not in entry:
                prompt = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=True))
                t0 = time.perf_counter()
                gen_text = generate(model, tok, prompt=prompt, max_tokens=384, sampler=greedy_sampler, verbose=False)
                ms = 1000.0 * (time.perf_counter() - t0)
                parsed = parse_mc_answer(gen_text, len(row["choices"]))
                fallback_used = parsed is None
                if parsed is None:
                    # Fallback to Direct prediction if CoT failed to emit parseable option
                    parsed = entry["direct"]["pred"]
                truncated = len(tok.encode(gen_text, add_special_tokens=False)) >= 380
                entry["cot"] = {
                    "pred": int(parsed),
                    "ms": ms,
                    "fallback": bool(fallback_used),
                    "truncated": bool(truncated),
                    "tail": gen_text[-140:],
                }

            base_cache[task][key] = entry
            if (idx - 15) % 10 == 0 or idx == 75:
                save_json(base_cache_path, base_cache)
                print(f"  [{task.upper()} Baselines] {idx - 15}/60 done", flush=True)
    save_json(base_cache_path, base_cache)

    del model, tok
    mx.clear_cache()
    gc.collect()

    # Step 3: Dev-only calibration + Held-out Test evaluation
    op_dev = [op_cache[str(i)] for i in DEV_SLICE]
    op_test = [op_cache[str(i)] for i in TEST_SLICE]
    mm_dev = [mm_cache[str(i)] for i in DEV_SLICE]
    mm_test = [mm_cache[str(i)] for i in TEST_SLICE]

    op_dev_def, _, _ = eval_op_items(op_dev)
    op_dev_hard = [hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in it["scenes"]], it["choices"])[0] for it in op_dev]
    op_dev_golds = [it["answer_index"] for it in op_dev]
    mm_dev_def, _, _ = eval_mm_items(mm_dev)
    mm_dev_hard = [hard_sat_whodunit(it["suspects"], [SuspectSceneClaim.from_dict(c) for c in it["claims"]])[0] for it in mm_dev]
    mm_dev_golds = [it["answer_index"] for it in mm_dev]

    op_best_cfg, op_dev_acc = calibrate_op_on_dev(op_dev)
    mm_best_cfg, mm_dev_acc = calibrate_mm_on_dev(mm_dev)
    print(f"\n[DEV n={len(op_dev)}] OP: Hard={sum(p==g for p,g in zip(op_dev_hard,op_dev_golds))}/16 SoftDef={sum(p==g for p,g in zip(op_dev_def,op_dev_golds))}/16 SoftCal={op_dev_acc}/16 cfg={op_best_cfg}", flush=True)
    print(f"[DEV n={len(mm_dev)}] MM: Hard={sum(p==g for p,g in zip(mm_dev_hard,mm_dev_golds))}/16 SoftDef={sum(p==g for p,g in zip(mm_dev_def,mm_dev_golds))}/16 SoftCal={mm_dev_acc}/16 cfg={mm_best_cfg}", flush=True)

    summary: Dict[str, Any] = {
        "split": {"dev": [0, 15], "test": [16, 75], "n_dev": len(DEV_SLICE), "n_test": len(TEST_SLICE)},
        "mm_null_ab_shifts": {k: round(float(v), 4) for k, v in ab_shifts.items()},
        "op_dev_calibration": {
            "hard_acc": f"{sum(p==g for p,g in zip(op_dev_hard,op_dev_golds))}/{len(op_dev)}",
            "soft_def_acc": f"{sum(p==g for p,g in zip(op_dev_def,op_dev_golds))}/{len(op_dev)}",
            "soft_cal_acc": f"{op_dev_acc}/{len(op_dev)}",
            "cfg": op_best_cfg,
        },
        "mm_dev_calibration": {
            "hard_acc": f"{sum(p==g for p,g in zip(mm_dev_hard,mm_dev_golds))}/{len(mm_dev)}",
            "soft_def_acc": f"{sum(p==g for p,g in zip(mm_dev_def,mm_dev_golds))}/{len(mm_dev)}",
            "soft_cal_acc": f"{mm_dev_acc}/{len(mm_dev)}",
            "cfg": mm_best_cfg,
        },
        "tasks": {},
    }

    # --- OP Summary ---
    op_golds = [it["answer_index"] for it in op_test]
    op_soft_def, _, op_soft_def_ms = eval_op_items(op_test)
    op_soft_cal, _, op_soft_cal_ms = eval_op_items(op_test, **op_best_cfg)
    op_hard_preds, op_hard_confs = [], []
    for it in op_test:
        hp, hc = hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in it["scenes"]], it["choices"])
        op_hard_preds.append(hp)
        op_hard_confs.append(int(hc))
    op_dir = [base_cache["op"][str(i)]["direct"]["pred"] for i in TEST_SLICE]
    op_dir_ms = float(np.mean([base_cache["op"][str(i)]["direct"]["ms"] for i in TEST_SLICE]))
    op_rag = [base_cache["op"][str(i)]["rag_top3"]["pred"] for i in TEST_SLICE]
    op_rag_ms = float(np.mean([base_cache["op"][str(i)]["rag_top3"]["ms"] for i in TEST_SLICE]))
    op_cot = [base_cache["op"][str(i)]["cot"]["pred"] for i in TEST_SLICE]
    op_cot_ms = float(np.mean([base_cache["op"][str(i)]["cot"]["ms"] for i in TEST_SLICE]))
    op_cot_fb = sum(int(base_cache["op"][str(i)]["cot"]["fallback"]) for i in TEST_SLICE)
    op_cot_tr = sum(int(base_cache["op"][str(i)]["cot"]["truncated"]) for i in TEST_SLICE)
    op_ext_ms = float(np.mean([it["extract_ms"] for it in op_test]))

    summary["tasks"]["object_placements"] = {
        "extract_offline_ms_per_story": round(op_ext_ms, 1),
        "methods": [
            summarize_method("Direct (Qwen3-1.7B)", op_dir, op_golds, op_dir_ms, ref_preds=op_soft_cal),
            summarize_method("Zero-Shot CoT (Qwen3-1.7B)", op_cot, op_golds, op_cot_ms, ref_preds=op_soft_cal, extra={"fallback": op_cot_fb, "truncated": op_cot_tr}),
            summarize_method("RAG Top-3 (0.6B+1.7B)", op_rag, op_golds, op_rag_ms, ref_preds=op_soft_cal),
            summarize_method("Hard-State Argmax", op_hard_preds, op_golds, op_soft_def_ms, ref_preds=op_soft_cal, extra={"conflict_rate": round(float(np.mean(op_hard_confs)), 4)}),
            summarize_method("Temporal SoftBus (Default)", op_soft_def, op_golds, op_soft_def_ms, ref_preds=op_soft_cal),
            summarize_method("Temporal SoftBus (Dev-Cal)", op_soft_cal, op_golds, op_soft_cal_ms),
        ],
        "error_ids_softbus_cal": [list(TEST_SLICE)[j] for j, (p, g) in enumerate(zip(op_soft_cal, op_golds)) if p != g],
    }

    # --- MM Summary ---
    mm_golds = [it["answer_index"] for it in mm_test]
    mm_soft_def, _, mm_soft_def_ms = eval_mm_items(mm_test)
    mm_soft_cal, _, mm_soft_cal_ms = eval_mm_items(mm_test, **mm_best_cfg)
    mm_hard_preds, mm_hard_stats = [], []
    for it in mm_test:
        hp, st = hard_sat_whodunit(it["suspects"], [SuspectSceneClaim.from_dict(c) for c in it["claims"]])
        mm_hard_preds.append(hp)
        mm_hard_stats.append(st)
    mm_unsat_rate = float(np.mean([s == "unsat" for s in mm_hard_stats]))
    mm_tie_rate = float(np.mean([s == "sat_tie" for s in mm_hard_stats]))
    mm_dir = [base_cache["mm"][str(i)]["direct"]["pred"] for i in TEST_SLICE]
    mm_dir_ms = float(np.mean([base_cache["mm"][str(i)]["direct"]["ms"] for i in TEST_SLICE]))
    mm_rag = [base_cache["mm"][str(i)]["rag_top3"]["pred"] for i in TEST_SLICE]
    mm_rag_ms = float(np.mean([base_cache["mm"][str(i)]["rag_top3"]["ms"] for i in TEST_SLICE]))
    mm_cot = [base_cache["mm"][str(i)]["cot"]["pred"] for i in TEST_SLICE]
    mm_cot_ms = float(np.mean([base_cache["mm"][str(i)]["cot"]["ms"] for i in TEST_SLICE]))
    mm_cot_fb = sum(int(base_cache["mm"][str(i)]["cot"]["fallback"]) for i in TEST_SLICE)
    mm_cot_tr = sum(int(base_cache["mm"][str(i)]["cot"]["truncated"]) for i in TEST_SLICE)
    mm_ext_ms = float(np.mean([it["extract_ms"] for it in mm_test]))

    summary["tasks"]["murder_mysteries"] = {
        "extract_offline_ms_per_story": round(mm_ext_ms, 1),
        "methods": [
            summarize_method("Direct (Qwen3-1.7B)", mm_dir, mm_golds, mm_dir_ms, ref_preds=mm_soft_cal),
            summarize_method("Zero-Shot CoT (Qwen3-1.7B)", mm_cot, mm_golds, mm_cot_ms, ref_preds=mm_soft_cal, extra={"fallback": mm_cot_fb, "truncated": mm_cot_tr}),
            summarize_method("RAG Top-3 (0.6B+1.7B)", mm_rag, mm_golds, mm_rag_ms, ref_preds=mm_soft_cal),
            summarize_method("Hard-SAT (No-Lie)", mm_hard_preds, mm_golds, mm_soft_def_ms, ref_preds=mm_soft_cal, extra={"unsat_rate": round(mm_unsat_rate, 4), "tie_rate": round(mm_tie_rate, 4)}),
            summarize_method("Temporal SoftBus (Default)", mm_soft_def, mm_golds, mm_soft_def_ms, ref_preds=mm_soft_cal),
            summarize_method("Temporal SoftBus (Dev-Cal)", mm_soft_cal, mm_golds, mm_soft_cal_ms),
        ],
        "error_ids_softbus_cal": [list(TEST_SLICE)[j] for j, (p, g) in enumerate(zip(mm_soft_cal, mm_golds)) if p != g],
    }

    out_path = RESULTS_DIR / "gate0_musr_summary.json"
    save_json(out_path, summary)
    print(f"\n=== GATE 0 MuSR SUMMARY (saved to {out_path}) ===")
    for tname, tdata in summary["tasks"].items():
        print(f"\nTask: {tname} (offline extract: {tdata['extract_offline_ms_per_story']} ms/story)")
        for m in tdata["methods"]:
            mc = m.get("mcnemar_vs_softbus_cal", {})
            p_str = f"p={mc['p_two_sided']:.4f}" if mc else "REF"
            print(
                f"  {m['name']:30s} | {m['correct']:2d}/{m['n']} ({m['accuracy']*100:5.1f}%) "
                f"CI=[{m['ci95'][0]*100:4.1f},{m['ci95'][1]*100:4.1f}] | {m['mean_ms']:7.1f} ms | {p_str}"
            )


if __name__ == "__main__":
    main()
