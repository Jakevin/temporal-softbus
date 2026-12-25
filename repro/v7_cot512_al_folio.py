#!/usr/bin/env python3
"""Uniform untruncated CoT-512 baseline on AutoLogic-Noisy-60 (n=60) and FOLIO Val (n=204).

Unifies ALL Table 8 CoT cells to `max_tokens=512` and logs exact truncation and
explicit `Answer:` parse rates on both frozen backbones (`Qwen3-1.7B` and
`Llama-3.2-3B-Instruct-4bit`).

Output: `data/results/gate7_cot512_al_folio.json`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import load as lm_load

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_musr_gate0 import QWEN17B, RESULTS_DIR
from repro.v7_auto_graph_experiments import AUTO_LOGIC_PATH, _clopper_pearson_95
from repro.v7_auto_graph_external import load_folio_items
from repro.v7_scale_ta_and_bbh import _run_cot_mc_512

OUT_PATH = RESULTS_DIR / "gate7_cot512_al_folio.json"
CKPT_PATH = RESULTS_DIR / ".gate7_cot512_ckpt.json"


def _summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    ok = sum(r["pred"] == r["gold"] for r in recs)
    tr = sum(r["truncated"] for r in recs)
    pa = sum(r["parsed_explicit"] for r in recs)
    return {
        "n": n,
        "correct": ok,
        "accuracy": round(ok / n, 4),
        "ci95": _clopper_pearson_95(ok, n),
        "mean_ms": round(float(np.mean([r["ms"] for r in recs])), 1),
        "truncated_count": tr,
        "truncated_rate": round(tr / n, 4),
        "parsed_explicit_count": pa,
        "parsed_explicit_rate": round(pa / n, 4),
    }


def _run_model(tag: str, model_path: str, al_items: List[Dict[str, Any]], fo_items: List[Dict[str, Any]], ckpt: Dict[str, Any]) -> Dict[str, Any]:
    if tag in ckpt and ckpt[tag].get("done"):
        print(f"Skipping {tag} (loaded from checkpoint)", flush=True)
        return ckpt[tag]
    st = ckpt.setdefault(tag, {"autologic": [], "folio": [], "done": False})
    print(f"\n=== Loading {tag}: {model_path} ===", flush=True)
    model, tok = lm_load(model_path)

    done_al = {r["idx"] for r in st["autologic"]}
    for j, it in enumerate(al_items):
        if j in done_al:
            continue
        pred, ms, trunc, parsed = _run_cot_mc_512(model, tok, it["passage"], it["question"], it["choices"])
        st["autologic"].append({
            "idx": j, "gold": int(it["answer_index"]), "pred": pred,
            "ms": round(ms, 1), "truncated": bool(trunc), "parsed_explicit": bool(parsed),
        })
        if (j + 1) % 20 == 0 or (j + 1) == len(al_items):
            CKPT_PATH.write_text(json.dumps(ckpt))
            ok = sum(r["pred"] == r["gold"] for r in st["autologic"])
            tr = sum(r["truncated"] for r in st["autologic"])
            print(f"  [{tag} AL60 CoT-512] {len(st['autologic'])}/60 | ok={ok} ({100*ok/len(st['autologic']):.1f}%) | trunc={tr}", flush=True)

    done_fo = {r["idx"] for r in st["folio"]}
    for j, it in enumerate(fo_items):
        idx = it["idx"]
        if idx in done_fo:
            continue
        pred, ms, trunc, parsed = _run_cot_mc_512(model, tok, it["passage"], it["question"], it["choices"])
        st["folio"].append({
            "idx": idx, "gold": int(it["answer_index"]), "pred": pred,
            "ms": round(ms, 1), "truncated": bool(trunc), "parsed_explicit": bool(parsed),
        })
        if (j + 1) % 30 == 0 or (j + 1) == len(fo_items):
            CKPT_PATH.write_text(json.dumps(ckpt))
            ok = sum(r["pred"] == r["gold"] for r in st["folio"])
            tr = sum(r["truncated"] for r in st["folio"])
            print(f"  [{tag} FOLIO CoT-512] {len(st['folio'])}/204 | ok={ok} ({100*ok/len(st['folio']):.1f}%) | trunc={tr}", flush=True)

    st["done"] = True
    CKPT_PATH.write_text(json.dumps(ckpt))
    del model, tok
    mx.clear_cache()
    gc.collect()
    return st


def main() -> None:
    t0 = time.perf_counter()
    al_items = json.loads(AUTO_LOGIC_PATH.read_text(encoding="utf-8"))
    fo_items = load_folio_items()
    ckpt = json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {}
    raw = {}
    for tag, mpath in [("qwen17b", QWEN17B), ("llama3b", LLAMA3B_PATH)]:
        raw[tag] = _run_model(tag, mpath, al_items, fo_items, ckpt)

    summary = {
        "autologic_noisy_60_cot_512": {tag: _summarize(raw[tag]["autologic"]) for tag in ("qwen17b", "llama3b")},
        "folio_val_204_cot_512": {tag: _summarize(raw[tag]["folio"]) for tag in ("qwen17b", "llama3b")},
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()
    print(f"\nSaved {OUT_PATH} ({summary['total_elapsed_s']}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
