"""Unified Soft-Factor Graph DSL / IR and Universal Min-Plus Tropical Solver.

Eliminates per-task hand-crafted solver code by compiling diverse reasoning
problems—both structured classical tasks (temporal epistemic tracking,
unreliable-narrator whodunits, relational team allocation) and LLM-generated
natural-language constraint graphs—into a single task-agnostic min-plus
factor graph solved by one exact solver (`solve_factor_graph`).

Pure Python (stdlib-only); zero GPU, MLX, or PyTorch dependency.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from itertools import permutations, product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .cartridge import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
)
from .energy_core import (
    _nll,
    _norm_triple,
    _normalize_loc_probs,
    _unary_log_odds_costs,
)

INF = 1e18


# ---------------------------------------------------------------------------
# Unified Soft-Factor Graph DSL / IR Primitives
# ---------------------------------------------------------------------------


@dataclass
class FactorVar:
    """Discrete random/latent variable with a finite domain."""

    name: str
    domain: List[str]


@dataclass
class UnaryEvidenceFactor:
    """Calibrated ternary (p_F, p_T, p_U) evidence factor attached to a variable.

    When `target_value` is a string, the cost for `var == target_value` is c_1
    (supporting truth) and for `var != target_value` is c_0 (refuting truth).
    When `reliability_var` is provided (domain ["0", "1"]), the effective weight
    scales self-reported statements by (1 - self_discount_weight) if r == "0".
    When `mode == "supports_only"`, only `var == target_value` pays c_1 (matching
    additive team-allocation skill factors).
    """

    var: str
    target_value: str
    p_F: float
    p_T: float
    p_U: float
    weight: float = 1.0
    reliability_var: Optional[str] = None
    self_discount_weight: float = 1.0
    mode: str = "binary"  # "binary" | "supports_only" | "refutes_only"
    polarity: str = "support"  # "support" | "exclude" (used by LLM DSL)
    label: str = ""


@dataclass
class StateTransitionFactor:
    """Temporal chain transition between `(x_prev, b_prev)` and `(x_next, b_next)`.

    Encodes factorized observation and move events (m_t, o_t) in {0, 1}^2 with
    physical-consistency penalties and optional initial-scene alignment.
    """

    step_idx: int
    phys_probs: Dict[str, float]
    obs_probs: Dict[str, float]
    lam_move: float = 0.2
    lam_obs: float = 0.2
    lam_phys: float = 1.5
    lam_init: float = 0.0
    obs_bias: float = 0.0
    move_bias: float = 0.0


@dataclass
class CardinalityFactor:
    """Cardinality constraint: count(var == target_value) == exact_k (soft penalty)."""

    vars: List[str]
    target_value: str
    exact_k: int = 1
    lam_card: float = 1e6
    label: str = ""


@dataclass
class PairwiseCompatFactor:
    """Pairwise compatibility table mapping `(val_a, val_b) -> energy cost`."""

    var_a: str
    var_b: str
    compat_costs: Dict[Tuple[str, str], float]
    weight: float = 1.0
    label: str = ""


@dataclass
class FactorGraphSpec:
    """Task-agnostic soft-energy factor graph specification."""

    variables: List[FactorVar]
    target_var: str
    unary_factors: List[UnaryEvidenceFactor] = field(default_factory=list)
    transition_factors: List[StateTransitionFactor] = field(default_factory=list)
    cardinality_factors: List[CardinalityFactor] = field(default_factory=list)
    pairwise_factors: List[PairwiseCompatFactor] = field(default_factory=list)
    prior_costs: Dict[Tuple[str, str], float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorGraphResult:
    """Output of the universal min-plus tropical factor-graph solver."""

    pred_value: str
    pred_idx: int
    energies: Dict[str, float]
    probs: Dict[str, float]
    best_assignment: Dict[str, Any]
    status: str  # "ok" | "unsat" | "tie"
    trajectory: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Softmin Normalization & Cost Helpers
# ---------------------------------------------------------------------------


def _softmin_probs(energies: Dict[str, float], domain: Sequence[str], tau: float) -> Dict[str, float]:
    vals = [energies[v] for v in domain]
    m = min(vals)
    if m >= INF / 2:
        u = 1.0 / max(len(domain), 1)
        return {v: u for v in domain}
    inv_t = 1.0 / max(tau, 1e-6)
    exps = [math.exp(-max(min((e - m) * inv_t, 500.0), -500.0)) for e in vals]
    z = sum(exps) or 1.0
    return {v: x / z for v, x in zip(domain, exps)}


def _hard_argmax_triple(p_F: float, p_T: float, p_U: float) -> int:
    """0=F, 1=T, 2=U."""
    pf, pt, pu = _norm_triple((p_F, p_T, p_U))
    return max((0, 1, 2), key=lambda i: (pf, pt, pu)[i])


def _unary_cost(f: UnaryEvidenceFactor, val: str, r_val: Optional[str], *, hard_limit: bool, eps: float) -> float:
    w = f.weight
    if f.reliability_var is not None and r_val is not None:
        if r_val == "0":
            w = f.weight * (1.0 - f.self_discount_weight)
    if w <= 0.0:
        return 0.0
    if hard_limit:
        arg = _hard_argmax_triple(f.p_F, f.p_T, f.p_U)
        if arg == 2:  # U
            return 0.0
        is_match = (val == f.target_value)
        if f.mode == "supports_only":
            # In hard mode, penalize mismatch when evidence asserts T
            if arg == 1 and not is_match:
                return INF
            if arg == 0 and is_match:
                return INF
            return 0.0
        if f.mode == "refutes_only":
            if arg == 1 and is_match:
                return INF
            return 0.0
        if f.mode == "requires":
            # Logical requirement H == target => statement holds
            if arg == 0 and is_match:
                return INF
            return 0.0
        # Standard binary (c_0 if val != target, c_1 if val == target)
        if arg == 1:  # T -> target must be True
            return 0.0 if is_match else INF
        # arg == 0 -> F -> target must be False
        return INF if is_match else 0.0

    c0, c1 = _unary_log_odds_costs((f.p_F, f.p_T, f.p_U), eps)
    if f.mode == "supports_only":
        return w * c1 if val == f.target_value else 0.0
    if f.mode == "refutes_only":
        return w * c0 if val == f.target_value else 0.0
    if f.mode == "requires":
        return w * (c1 - c0) if val == f.target_value else 0.0
    return w * (c1 if val == f.target_value else c0)


# ---------------------------------------------------------------------------
# Universal Exact Min-Plus Tropical Solver
# ---------------------------------------------------------------------------


def _solve_temporal_chain(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool,
    eps: float,
    tau: float,
) -> FactorGraphResult:
    """Exact O(T L^2) min-sum Viterbi DP over temporal transition factors."""
    locs = list(spec.metadata["locations"])
    L = len(locs)
    transitions = sorted(spec.transition_factors, key=lambda tf: tf.step_idx)
    if not transitions:
        energies = {loc: 0.0 for loc in locs}
        return FactorGraphResult(
            pred_value=locs[0],
            pred_idx=0,
            energies=energies,
            probs=_softmin_probs(energies, locs, tau),
            best_assignment={spec.target_var: locs[0]},
            status="ok",
            trajectory=[],
        )

    lam_phys0 = transitions[0].lam_phys
    prior_dp = [[0.0 if xi == bi else lam_phys0 for bi in range(L)] for xi in range(L)]
    T = len(transitions)
    dp = [[[INF] * L for _ in range(L)] for _ in range(T)]
    back: List[List[List[Optional[Tuple[int, int, int, int]]]]] = [
        [[None] * L for _ in range(L)] for _ in range(T)
    ]

    for t, tf in enumerate(transitions):
        prev_dp = prior_dp if t == 0 else dp[t - 1]
        pt = _normalize_loc_probs(tf.phys_probs, locs)
        ot = _normalize_loc_probs(tf.obs_probs, locs)

        if hard_limit:
            mp = max(["NONE"] + locs, key=lambda k: pt[k])
            op = max(["NONE"] + locs, key=lambda k: ot[k])
            c_m0 = 0.0 if mp == "NONE" else INF
            c_o0 = 0.0 if op == "NONE" else INF
            c_m1 = [0.0 if loc == mp else INF for loc in locs]
            c_o1 = [0.0 if loc == op else INF for loc in locs]
        else:
            c_m0 = _nll(pt["NONE"], eps)
            c_o0 = _nll(ot["NONE"], eps)
            c_m1 = [_nll(pt[loc], eps) + tf.lam_move - tf.move_bias for loc in locs]
            c_o1 = [_nll(ot[loc], eps) + tf.lam_obs - tf.obs_bias for loc in locs]

        best_any_x_for_b = [min((prev_dp[xp][bi], xp) for xp in range(L)) for bi in range(L)]
        best_any_b_for_x = [min((prev_dp[xi][bp], bp) for bp in range(L)) for xi in range(L)]
        best_any_val = INF
        best_any_pair = (0, 0)
        for xp in range(L):
            for bp in range(L):
                v = prev_dp[xp][bp]
                if v < best_any_val:
                    best_any_val = v
                    best_any_pair = (xp, bp)

        for xi in range(L):
            for bi in range(L):
                align_pen = tf.lam_phys if xi != bi else 0.0
                init_pen = tf.lam_init if xi != bi else 0.0

                cand_00 = (prev_dp[xi][bi] + c_m0 + c_o0 + init_pen, (xi, bi, 0, 0))
                px_val, px = best_any_x_for_b[bi]
                cand_10 = (px_val + c_m1[xi] + c_o0 + init_pen, (px, bi, 1, 0))
                pb_val, pb = best_any_b_for_x[xi]
                cand_01 = (pb_val + c_m0 + c_o1[bi] + align_pen + init_pen, (xi, pb, 0, 1))
                cand_11 = (
                    best_any_val + c_m1[xi] + c_o1[bi] + align_pen + init_pen,
                    (best_any_pair[0], best_any_pair[1], 1, 1),
                )
                be, binfo = min(cand_00, cand_10, cand_01, cand_11, key=lambda x: x[0])
                dp[t][xi][bi] = be
                back[t][xi][bi] = binfo

    energies: Dict[str, float] = {}
    best_x_for_b: Dict[int, int] = {}
    for bi, b_loc in enumerate(locs):
        bv, bx = min((dp[T - 1][xi][bi], xi) for xi in range(L))
        energies[b_loc] = float(bv)
        best_x_for_b[bi] = bx

    pred_idx = min(range(L), key=lambda i: energies[locs[i]])
    min_e = energies[locs[pred_idx]]
    status = "unsat" if (hard_limit and min_e >= INF / 2) else "ok"

    traj: List[Dict[str, Any]] = []
    cur_x, cur_b = best_x_for_b[pred_idx], pred_idx
    for t in range(T - 1, -1, -1):
        info = back[t][cur_x][cur_b]
        if info is None:
            px, pb, me, oe = cur_x, cur_b, 1, 1
        else:
            px, pb, me, oe = info
        traj.append(
            {
                "scene_idx": transitions[t].step_idx,
                "phys_loc": locs[cur_x],
                "belief_loc": locs[cur_b],
                "move_event": me,
                "obs_event": oe,
                "cum_energy": float(dp[t][cur_x][cur_b]),
            }
        )
        cur_x, cur_b = px, pb
    traj.reverse()
    return FactorGraphResult(
        pred_value=locs[pred_idx],
        pred_idx=pred_idx,
        energies=energies,
        probs=_softmin_probs(energies, locs, tau),
        best_assignment={spec.target_var: locs[pred_idx], "final_phys": locs[best_x_for_b[pred_idx]]},
        status=status,
        trajectory=traj,
    )


def _solve_whodunit_factorized(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool,
    eps: float,
    tau: float,
) -> FactorGraphResult:
    """Exact O(|S|^2 * 16) factorized solver for reliability-gated whodunit IR."""
    suspects = list(spec.metadata["suspects"])
    lam_lie_g = float(spec.metadata["lam_lie_guilty"])
    lam_lie_i = float(spec.metadata["lam_lie_innocent"])
    lam_uniq = float(spec.metadata["lam_uniq"])

    by_suspect: Dict[str, List[UnaryEvidenceFactor]] = {s: [] for s in suspects}
    for uf in spec.unary_factors:
        s = uf.var.split("::", 1)[1]
        if s in by_suspect:
            by_suspect[s].append(uf)

    def _table(sus: str, lam_lie: float) -> Dict[Tuple[int, int, int, int], float]:
        out: Dict[Tuple[int, int, int, int], float] = {}
        ufs = by_suspect[sus]
        for M, V, O, r in product((0, 1), repeat=4):
            if hard_limit and r == 0:
                out[(M, V, O, r)] = INF
                continue
            e = lam_lie if r == 0 else 0.0
            pillar_map = {"M": str(M), "V": str(V), "O": str(O)}
            r_str = str(r)
            for uf in ufs:
                pk = uf.var.split("::", 1)[0]
                e += _unary_cost(uf, pillar_map[pk], r_str, hard_limit=hard_limit, eps=eps)
            out[(M, V, O, r)] = float(e)
        return out

    best_g: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {}
    best_i: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {}
    for s in suspects:
        tg = _table(s, lam_lie_g)
        ti = _table(s, lam_lie_i)
        best_g[s] = min(((tg[(1, 1, 1, r)], (1, 1, 1, r)) for r in (0, 1)), key=lambda x: x[0])
        i_cands = []
        for st, val in ti.items():
            pen = (INF if hard_limit else lam_uniq) if (st[0] == 1 and st[1] == 1 and st[2] == 1) else 0.0
            i_cands.append((val + pen, st))
        best_i[s] = min(i_cands, key=lambda x: x[0])

    total_i = sum(best_i[s][0] for s in suspects)
    energies = {h: float(total_i - best_i[h][0] + best_g[h][0]) for h in suspects}
    pred_idx = min(range(len(suspects)), key=lambda i: energies[suspects[i]])
    winner = suspects[pred_idx]
    finite_cands = [s for s in suspects if energies[s] < INF / 2]
    if hard_limit:
        if not finite_cands:
            status = "unsat"
        elif len(finite_cands) > 1:
            status = "tie"
        else:
            status = "ok"
    else:
        status = "ok"
    best_assign: Dict[str, Any] = {spec.target_var: winner}
    for s in suspects:
        m, v, o, r = best_g[s][1] if s == winner else best_i[s][1]
        best_assign[s] = {"M": m, "V": v, "O": o, "r_s": r}
    return FactorGraphResult(
        pred_value=winner,
        pred_idx=pred_idx,
        energies=energies,
        probs=_softmin_probs(energies, suspects, tau),
        best_assignment=best_assign,
        status=status,
    )


def _solve_general_target_factor_graph(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool,
    eps: float,
    tau: float,
) -> FactorGraphResult:
    """Universal discrete solver over arbitrary factor graphs with a target variable.

    When auxiliary variables exist beyond `target_var`, computes exact minimum
    energy over auxiliary assignments by enumeration (for small domains) or
    single-variable factorization when factors attach solely to `target_var`.
    Supports unary support/exclude clauses, hard-limit UNSAT detection, pairwise
    compatibility terms, cardinality constraints, and prior costs.
    """
    var_map = {v.name: v for v in spec.variables}
    target = var_map[spec.target_var]
    domain = list(target.domain)
    aux_vars = [v for v in spec.variables if v.name != spec.target_var]

    def _eval_assignment(assign: Dict[str, str]) -> float:
        e = 0.0
        for (vn, val), cost in spec.prior_costs.items():
            if assign.get(vn) == val:
                e += cost
        for uf in spec.unary_factors:
            if uf.var not in assign:
                continue
            r_val = assign.get(uf.reliability_var) if uf.reliability_var else None
            e += _unary_cost(uf, assign[uf.var], r_val, hard_limit=hard_limit, eps=eps)
            if hard_limit and e >= INF:
                return INF
        for pf in spec.pairwise_factors:
            if pf.var_a in assign and pf.var_b in assign:
                c = pf.compat_costs.get((assign[pf.var_a], assign[pf.var_b]), 0.0)
                e += pf.weight * c
                if hard_limit and e >= INF:
                    return INF
        for cf in spec.cardinality_factors:
            cnt = sum(1 for vn in cf.vars if assign.get(vn) == cf.target_value)
            if cnt != cf.exact_k:
                e += INF if hard_limit else cf.lam_card * abs(cnt - cf.exact_k)
                if hard_limit and e >= INF:
                    return INF
        return float(e)

    energies: Dict[str, float] = {}
    best_assigns: Dict[str, Dict[str, str]] = {}

    if not aux_vars:
        for h in domain:
            a = {spec.target_var: h}
            energies[h] = _eval_assignment(a)
            best_assigns[h] = a
    else:
        # Check exact combinatorial size; optimize cleanly when small
        aux_domains = [v.domain for v in aux_vars]
        total = 1
        for d in aux_domains:
            total *= len(d)
        if total <= 4096:
            for h in domain:
                best_e = INF
                best_a: Dict[str, str] = {spec.target_var: h}
                for combo in product(*aux_domains):
                    a = {spec.target_var: h}
                    for v, val in zip(aux_vars, combo):
                        a[v.name] = val
                    val_e = _eval_assignment(a)
                    if val_e < best_e:
                        best_e = val_e
                        best_a = a
                energies[h] = float(best_e)
                best_assigns[h] = best_a
        else:
            # Independent auxiliary minimization (exact when aux vars don't couple)
            for h in domain:
                a = {spec.target_var: h}
                for v in aux_vars:
                    best_v = v.domain[0]
                    best_ve = INF
                    for cand in v.domain:
                        a[v.name] = cand
                        ve = _eval_assignment(a)
                        if ve < best_ve:
                            best_ve = ve
                            best_v = cand
                    a[v.name] = best_v
                energies[h] = float(_eval_assignment(a))
                best_assigns[h] = dict(a)

    pred_idx = min(range(len(domain)), key=lambda i: energies[domain[i]])
    winner = domain[pred_idx]
    min_e = energies[winner]
    if hard_limit:
        sat_vals = [h for h in domain if energies[h] < INF / 2]
        if not sat_vals:
            status = "unsat"
        elif len(sat_vals) > 1 and sum(1 for h in sat_vals if abs(energies[h] - min_e) < 1e-9) > 1:
            status = "tie"
        else:
            status = "ok"
    else:
        status = "ok"
    return FactorGraphResult(
        pred_value=winner,
        pred_idx=pred_idx,
        energies=energies,
        probs=_softmin_probs(energies, domain, tau),
        best_assignment=best_assigns[winner],
        status=status,
    )


def _solve_kleene3_conjunction(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool,
    eps: float,
    tau: float,
) -> FactorGraphResult:
    """Tropical Kleene-3 (K3) soft conjunction over decomposed requirement checks.

    Domain is fixed to `["True", "False", "Uncertain"]`.
      - Soft (`hard_limit=False`):
          E("True")      = sum_i -log(p_T,i + eps)
          E("False")     = min_i -log(p_F,i + eps)
          E("Uncertain") = min_i -log(p_U,i + eps) + sum_i -log(max(1 - p_F,i, 0) + eps)
      - Hard (`hard_limit=True`):
          * `hard_mode == "unanimity"` (default, Logic-LM style): each check's argmax
            forces all other verdicts to INF; disagreement yields status="unsat".
          * `hard_mode == "kleene3"`: exact hard one-hot K3 truth table (True iff all T,
            False iff any F, else Uncertain; zero UNSAT).
    """
    domain = ["True", "False", "Uncertain"]
    checks = list(spec.metadata.get("checks", []))
    hard_mode = str(spec.metadata.get("hard_mode", "unanimity"))

    if not checks:
        energies = {v: 0.0 for v in domain}
        return FactorGraphResult(
            pred_value="Uncertain",
            pred_idx=2,
            energies=energies,
            probs=_softmin_probs(energies, domain, tau),
            best_assignment={spec.target_var: "Uncertain"},
            status="ok",
        )

    if not hard_limit:
        e_true = sum(-math.log(max(float(c["p_T"]), 0.0) + eps) for c in checks)
        e_false = min(-math.log(max(float(c["p_F"]), 0.0) + eps) for c in checks)
        e_unc = min(-math.log(max(float(c["p_U"]), 0.0) + eps) for c in checks) + sum(
            -math.log(max(1.0 - float(c["p_F"]), 0.0) + eps) for c in checks
        )
        energies = {"True": float(e_true), "False": float(e_false), "Uncertain": float(e_unc)}
        pred_idx = min(range(len(domain)), key=lambda i: energies[domain[i]])
        winner = domain[pred_idx]
        return FactorGraphResult(
            pred_value=winner,
            pred_idx=pred_idx,
            energies=energies,
            probs=_softmin_probs(energies, domain, tau),
            best_assignment={spec.target_var: winner},
            status="ok",
        )

    # Hard mode
    args = [_hard_argmax_triple(c["p_F"], c["p_T"], c["p_U"]) for c in checks]  # 0=F, 1=T, 2=U
    if hard_mode == "kleene3":
        if any(a == 0 for a in args):
            winner = "False"
        elif all(a == 1 for a in args):
            winner = "True"
        else:
            winner = "Uncertain"
        energies = {v: (0.0 if v == winner else INF) for v in domain}
        pred_idx = domain.index(winner)
        return FactorGraphResult(
            pred_value=winner,
            pred_idx=pred_idx,
            energies=energies,
            probs=_softmin_probs(energies, domain, tau),
            best_assignment={spec.target_var: winner},
            status="ok",
        )

    # Logic-LM unanimity hard intersection
    arg_to_verdict = {1: "True", 0: "False", 2: "Uncertain"}
    energies = {v: 0.0 for v in domain}
    for a in args:
        req_v = arg_to_verdict[a]
        for v in domain:
            if v != req_v:
                energies[v] = INF
    pred_idx = min(range(len(domain)), key=lambda i: energies[domain[i]])
    winner = domain[pred_idx]
    status = "unsat" if all(energies[v] >= INF / 2 for v in domain) else "ok"
    return FactorGraphResult(
        pred_value=winner,
        pred_idx=pred_idx,
        energies=energies,
        probs=_softmin_probs(energies, domain, tau),
        best_assignment={spec.target_var: winner},
        status=status,
    )


def _solve_permutation_order(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool,
    eps: float,
    tau: float,
) -> FactorGraphResult:
    """Exact min-plus solver over linear permutations of K entities (K <= 6).

    Encodes pairwise precedence factors `(a, b, (p_F, p_T, p_U))` where `sat = perm[a] < perm[b]`,
    unary rank factors `(a, probs_K)`, and a soft target-rank query distribution `target_rank_probs`.
    """
    entities = list(spec.metadata["entities"])
    K = len(entities)
    pair_factors = list(spec.metadata.get("pair_factors", []))
    rank_factors = list(spec.metadata.get("rank_factors", []))
    tr_probs = list(spec.metadata.get("target_rank_probs", [1.0 / K] * K))
    tr_hard = max(range(K), key=lambda r: tr_probs[r])

    best_per_ent = [INF] * K
    best_assigns: List[Dict[str, int]] = [{} for _ in range(K)]

    for perm in permutations(range(K)):
        e = 0.0
        for a, b, triple in pair_factors:
            sat = perm[a] < perm[b]
            if hard_limit:
                arg = _hard_argmax_triple(*triple)
                if arg == 1 and not sat:
                    e = INF
                    break
                if arg == 0 and sat:
                    e = INF
                    break
            else:
                c0, c1 = _unary_log_odds_costs(triple, eps)
                e += c1 if sat else c0
        if e >= INF:
            continue
        for a, probs_k in rank_factors:
            if hard_limit:
                br = max(range(K), key=lambda r: probs_k[r])
                if perm[a] != br:
                    e = INF
                    break
            else:
                e += _nll(probs_k[perm[a]], eps)
        if e >= INF:
            continue
        for ei in range(K):
            if hard_limit:
                if perm[ei] == tr_hard and e < best_per_ent[ei]:
                    best_per_ent[ei] = float(e)
                    best_assigns[ei] = {entities[j]: perm[j] + 1 for j in range(K)}
            else:
                etot = float(e + _nll(tr_probs[perm[ei]], eps))
                if etot < best_per_ent[ei]:
                    best_per_ent[ei] = etot
                    best_assigns[ei] = {entities[j]: perm[j] + 1 for j in range(K)}

    energies = {entities[i]: float(best_per_ent[i]) for i in range(K)}
    pred_idx = min(range(K), key=lambda i: energies[entities[i]])
    winner = entities[pred_idx]
    status = "unsat" if (hard_limit and all(energies[en] >= INF / 2 for en in entities)) else "ok"
    return FactorGraphResult(
        pred_value=winner,
        pred_idx=pred_idx,
        energies=energies,
        probs=_softmin_probs(energies, entities, tau),
        best_assignment=best_assigns[pred_idx] or {spec.target_var: winner},
        status=status,
    )


def solve_factor_graph(
    spec: FactorGraphSpec,
    *,
    hard_limit: bool = False,
    eps: float = 1e-4,
    tau: float = 0.25,
) -> FactorGraphResult:
    """Single universal min-plus tropical solver for any `FactorGraphSpec`.

    Automatically dispatches:
      - Exact O(T L^2) Viterbi DP when `transition_factors` are present.
      - Exact factorized reliability-gated minimization for `"whodunit_mmo"` IR.
      - Tropical Kleene-3 (K3) conjunction for `"kleene3_conjunction"` IR.
      - Exact permutation linear-order solver for `"permutation_order"` IR.
      - Exact general target/auxiliary discrete factor-graph solver otherwise.
    """
    if spec.transition_factors:
        return _solve_temporal_chain(spec, hard_limit=hard_limit, eps=eps, tau=tau)
    if spec.metadata.get("ir_family") == "whodunit_mmo":
        return _solve_whodunit_factorized(spec, hard_limit=hard_limit, eps=eps, tau=tau)
    if spec.metadata.get("ir_family") == "kleene3_conjunction":
        return _solve_kleene3_conjunction(spec, hard_limit=hard_limit, eps=eps, tau=tau)
    if spec.metadata.get("ir_family") == "permutation_order":
        return _solve_permutation_order(spec, hard_limit=hard_limit, eps=eps, tau=tau)
    return _solve_general_target_factor_graph(spec, hard_limit=hard_limit, eps=eps, tau=tau)


# ---------------------------------------------------------------------------
# Exact Reduction Compilers (Legacy Solvers -> Unified FactorGraphSpec)
# ---------------------------------------------------------------------------


def compile_epistemic_to_ir(
    scenes: Sequence[SceneBeliefPotential],
    locations: Sequence[str],
    lam_move: float = 0.2,
    lam_obs: float = 0.2,
    lam_phys: float = 1.5,
    lam_init: float = 1.5,
    obs_bias: float = 0.0,
    move_bias: float = 0.0,
) -> FactorGraphSpec:
    """Compile temporal epistemic tracking into a unified `FactorGraphSpec`."""
    locs = list(locations)
    norm_phys = [_normalize_loc_probs(sc.phys_probs, locs) for sc in scenes]
    t_init = next((t for t in range(len(scenes)) if norm_phys[t]["NONE"] < 0.90), 0)
    tfs = [
        StateTransitionFactor(
            step_idx=t,
            phys_probs=dict(sc.phys_probs),
            obs_probs=dict(sc.obs_probs),
            lam_move=lam_move,
            lam_obs=lam_obs,
            lam_phys=lam_phys,
            lam_init=lam_init if t == t_init else 0.0,
            obs_bias=obs_bias,
            move_bias=move_bias,
        )
        for t, sc in enumerate(scenes)
    ]
    return FactorGraphSpec(
        variables=[FactorVar(name="H_belief", domain=locs)],
        target_var="H_belief",
        transition_factors=tfs,
        metadata={"ir_family": "temporal_epistemic", "locations": locs},
    )


def compile_whodunit_to_ir(
    suspects: Sequence[str],
    claims: Sequence[SuspectSceneClaim],
    lam_lie_guilty: float = 0.6,
    lam_lie_innocent: float = 1.8,
    lam_uniq: float = 1e6,
    self_discount_weight: float = 1.0,
) -> FactorGraphSpec:
    """Compile unreliable-narrator whodunit into a unified `FactorGraphSpec`."""
    sus_list = list(suspects)
    variables = [FactorVar(name="H_culprit", domain=sus_list)]
    unary_factors: List[UnaryEvidenceFactor] = []
    for s in sus_list:
        for pk in ("M", "V", "O"):
            variables.append(FactorVar(name=f"{pk}::{s}", domain=["0", "1"]))
        variables.append(FactorVar(name=f"r::{s}", domain=["0", "1"]))
    for cl in claims:
        if cl.suspect not in sus_list:
            continue
        w_self = min(max(float(cl.speaker_is_self), 0.0), 1.0)
        w_obj = 1.0 - w_self
        # Exact linear decomposition into objective (reliability-free) + self (reliability-gated)
        for pk, triple in (("M", cl.p_means), ("V", cl.p_motive), ("O", cl.p_opp)):
            pf, pt, pu = triple
            if w_obj > 0.0:
                unary_factors.append(
                    UnaryEvidenceFactor(
                        var=f"{pk}::{cl.suspect}",
                        target_value="1",
                        p_F=pf,
                        p_T=pt,
                        p_U=pu,
                        weight=w_obj,
                        reliability_var=None,
                        self_discount_weight=0.0,
                    )
                )
            if w_self > 0.0:
                unary_factors.append(
                    UnaryEvidenceFactor(
                        var=f"{pk}::{cl.suspect}",
                        target_value="1",
                        p_F=pf,
                        p_T=pt,
                        p_U=pu,
                        weight=w_self,
                        reliability_var=f"r::{cl.suspect}",
                        self_discount_weight=self_discount_weight,
                    )
                )
    return FactorGraphSpec(
        variables=variables,
        target_var="H_culprit",
        unary_factors=unary_factors,
        metadata={
            "ir_family": "whodunit_mmo",
            "suspects": sus_list,
            "lam_lie_guilty": lam_lie_guilty,
            "lam_lie_innocent": lam_lie_innocent,
            "lam_uniq": lam_uniq,
            "self_discount_weight": self_discount_weight,
        },
    )


def compile_team_allocation_to_ir(
    pot: TeamAllocationPotential,
    lam_syn: float = 1.0,
    lam_skill: float = 1.0,
    pair_conflict_boost: float = 1.0,
) -> FactorGraphSpec:
    """Compile relational team allocation into a unified `FactorGraphSpec`."""
    from itertools import combinations

    choice_ids = [str(i) for i in range(len(pot.choices))]
    unary_factors: List[UnaryEvidenceFactor] = []
    for ci, assign in enumerate(pot.choices):
        cid = str(ci)
        for p, r in assign.items():
            key = f"{p}||{r}"
            if key in pot.skill_probs:
                pf, pt, pu = pot.skill_probs[key]
                unary_factors.append(
                    UnaryEvidenceFactor(
                        var="H_choice",
                        target_value=cid,
                        p_F=pf,
                        p_T=pt,
                        p_U=pu,
                        weight=lam_skill,
                        mode="supports_only",
                        label=f"skill:{p}->{r}",
                    )
                )
        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            pk = f"{p1}||{p2}"
            if pk not in pot.pair_probs:
                continue
            pf, pt, pu = pot.pair_probs[pk]
            if assign[p1] == assign[p2]:
                unary_factors.append(
                    UnaryEvidenceFactor(
                        var="H_choice",
                        target_value=cid,
                        p_F=pf,
                        p_T=pt,
                        p_U=pu,
                        weight=lam_syn,
                        mode="supports_only",
                        label=f"syn:{p1},{p2}",
                    )
                )
            else:
                unary_factors.append(
                    UnaryEvidenceFactor(
                        var="H_choice",
                        target_value=cid,
                        p_F=pf,
                        p_T=pt,
                        p_U=pu,
                        weight=lam_syn * pair_conflict_boost,
                        mode="refutes_only",
                        label=f"clash:{p1},{p2}",
                    )
                )
    return FactorGraphSpec(
        variables=[FactorVar(name="H_choice", domain=choice_ids)],
        target_var="H_choice",
        unary_factors=unary_factors,
        metadata={"ir_family": "team_allocation"},
    )


# ---------------------------------------------------------------------------
# Task-Agnostic LLM-Generated Factor-Graph JSON DSL Parser & Compiler
# ---------------------------------------------------------------------------

VALID_FACTOR_TYPES = {
    "evidence_support",
    "evidence_exclude",
    "alibi_conflict",
    "constraint_match",
    "constraint_violation",
    "reliability_gate",
    "support",
    "exclude",
    "penalty",
}


def _match_candidate(raw: str, candidates: Sequence[str]) -> Optional[str]:
    if not raw:
        return None
    r = raw.strip().lower()
    for c in candidates:
        if r == c.strip().lower():
            return c
    for c in candidates:
        cl = c.strip().lower()
        if r in cl or cl in r:
            return c
    # Token overlap fallback
    r_toks = set(re.findall(r"[a-z0-9]+", r))
    if not r_toks:
        return None
    best_c, best_ov = None, 0
    for c in candidates:
        c_toks = set(re.findall(r"[a-z0-9]+", c.lower()))
        ov = len(r_toks & c_toks)
        if ov > best_ov:
            best_ov = ov
            best_c = c
    return best_c if best_ov >= 1 else None


def parse_llm_factor_graph_json(
    raw_text: str,
    candidates: Sequence[str],
    *,
    max_factors: int = 16,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Parse and validate a JSON soft-factor graph emitted by a frozen LLM.

    Never fabricates fake clauses on failure: returns `([], False)` if JSON
    extraction fails or yields zero valid candidate-linked clauses.
    """
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()

    obj: Any = None
    # Try direct JSON parse, then outermost {...} or [...] slice
    for attempt in (text,):
        try:
            obj = json.loads(attempt)
            break
        except Exception:
            pass
    if obj is None:
        m_obj = re.search(r"\{.*\}", text, flags=re.S)
        m_arr = re.search(r"\[.*\]", text, flags=re.S)
        for cand_str in (m_obj.group(0) if m_obj else None, m_arr.group(0) if m_arr else None):
            if not cand_str:
                continue
            try:
                obj = json.loads(cand_str)
                break
            except Exception:
                continue
    if obj is None:
        # Clean truncated-JSON complete-object recovery: never fabricates clauses;
        # extracts solely syntactically complete `{...}` clause dicts emitted before truncation.
        recovered: List[Dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]*\"candidate\"[^{}]*\"statement\"[^{}]*\}", text, flags=re.S):
            try:
                d = json.loads(m.group(0))
                if isinstance(d, dict):
                    recovered.append(d)
            except Exception:
                continue
        if not recovered:
            return [], False
        raw_list = recovered
    else:
        raw_list = None
        if isinstance(obj, list):
            raw_list = obj
        elif isinstance(obj, dict):
            for k in ("factors", "constraints", "clues", "edges", "clauses"):
                if isinstance(obj.get(k), list):
                    raw_list = obj[k]
                    break
        if not isinstance(raw_list, list):
            return [], False

    cleaned: List[Dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_cand = str(item.get("candidate") or item.get("target") or item.get("entity") or item.get("suspect") or "")
        cand = _match_candidate(raw_cand, candidates)
        if cand is None:
            continue
        ftype = str(item.get("factor_type") or item.get("type") or "evidence_support").strip().lower()
        pol = str(item.get("polarity") or "").strip().lower()
        if ftype in ("evidence_exclude", "alibi_conflict", "constraint_violation", "exclude", "penalty"):
            polarity = "exclude"
        elif pol in ("exclude", "against", "neg", "negative", "refute", "contradict", "violate", "false"):
            polarity = "exclude"
        else:
            polarity = "support"
        if ftype not in VALID_FACTOR_TYPES:
            ftype = "evidence_exclude" if polarity == "exclude" else "evidence_support"
        stmt = str(item.get("statement") or item.get("claim") or item.get("clue") or item.get("evidence") or "").strip()
        if len(stmt) < 4:
            continue
        try:
            w = float(item.get("weight", 1.0))
            if not math.isfinite(w) or w <= 0.0:
                w = 1.0
            w = min(max(w, 0.25), 3.0)
        except Exception:
            w = 1.0
        sec_raw = str(item.get("secondary_candidate") or "").strip()
        sec_cand = _match_candidate(sec_raw, candidates) if sec_raw else None
        is_self = bool(item.get("is_self_report", False) or item.get("reliability_risk", False))
        cleaned.append(
            {
                "factor_type": ftype,
                "candidate": cand,
                "secondary_candidate": sec_cand,
                "polarity": polarity,
                "statement": stmt[:280],
                "weight": round(w, 3),
                "is_self_report": is_self,
            }
        )
        if len(cleaned) >= max_factors:
            break

    return cleaned, len(cleaned) > 0


def build_auto_factor_graph_from_clauses(
    candidates: Sequence[str],
    grounded_clauses: Sequence[Dict[str, Any]],
    *,
    lam_self_discount: float = 0.5,
    exclude_weight_scale: float = 1.0,
) -> FactorGraphSpec:
    """Compile LLM-generated, Soft-IR-grounded clauses into one `FactorGraphSpec`.

    Every grounded clause must contain:
      - `candidate`: target candidate string in `candidates`
      - `polarity`: `"support"` or `"exclude"`
      - `p_F`, `p_T`, `p_U`: calibrated ternary Soft-IR probabilities
      - `weight`: positive scalar importance weight (default 1.0)
      - optional `is_self_report`: downweight self-exonerating alibi claims
    """
    cands = list(candidates)
    unary_factors: List[UnaryEvidenceFactor] = []
    for i, cl in enumerate(grounded_clauses):
        cand = cl["candidate"]
        if cand not in cands:
            continue
        pol = cl.get("polarity", "support")
        w = float(cl.get("weight", 1.0))
        if cl.get("is_self_report", False):
            w *= lam_self_discount
        pf, pt, pu = float(cl["p_F"]), float(cl["p_T"]), float(cl["p_U"])
        if pol == "exclude":
            # Unswapped (p_F, p_T, p_U) with mode="refutes_only":
            #   - Soft: pays w * c_0(p_F, p_T, p_U) for `cand`, which is HIGH when p_T is high
            #     ("YES, evidence rules out cand") and 0 when p_F is high ("NO, does not rule out").
            #   - Hard: if argmax == T (1), assigns INF to `cand`; F/U incur 0.
            unary_factors.append(
                UnaryEvidenceFactor(
                    var="H_target",
                    target_value=cand,
                    p_F=pf,
                    p_T=pt,
                    p_U=pu,
                    weight=w * exclude_weight_scale,
                    mode="refutes_only",
                    polarity="exclude",
                    label=cl.get("statement", f"ex_{i}")[:60],
                )
            )
        else:
            # Unswapped (p_F, p_T, p_U) with mode="binary":
            #   - Soft: `cand` pays w * c_1 (0 when p_T high), others pay w * c_0 (high when p_T high).
            #     Adds exact Bayesian log-odds credit to the supported candidate!
            #   - Hard: if argmax == T (1), forces `val == cand` (others INF); if F (0), excludes `cand`.
            unary_factors.append(
                UnaryEvidenceFactor(
                    var="H_target",
                    target_value=cand,
                    p_F=pf,
                    p_T=pt,
                    p_U=pu,
                    weight=w,
                    mode="binary",
                    polarity="support",
                    label=cl.get("statement", f"sup_{i}")[:60],
                )
            )
    return FactorGraphSpec(
        variables=[FactorVar(name="H_target", domain=cands)],
        target_var="H_target",
        unary_factors=unary_factors,
        metadata={"ir_family": "auto_dsl", "num_clauses": len(unary_factors)},
    )


def build_requirement_factor_graph(
    candidates: Sequence[str],
    grounded_by_cand: Dict[str, Sequence[Dict[str, Any]]],
) -> FactorGraphSpec:
    """Compile per-candidate atomic requirements (`H == c => req`) into one `FactorGraphSpec`.

    Uses `mode="requires"`: signed log-odds `c_1 - c_0` in soft mode, and hard `INF`
    disqualification when any requirement's argmax is `F` (`hard_limit=True`).
    """
    cands = list(candidates)
    unary_factors: List[UnaryEvidenceFactor] = []
    for cand in cands:
        for i, req in enumerate(grounded_by_cand.get(cand, [])):
            unary_factors.append(
                UnaryEvidenceFactor(
                    var="H_target",
                    target_value=cand,
                    p_F=float(req["p_F"]),
                    p_T=float(req["p_T"]),
                    p_U=float(req["p_U"]),
                    weight=float(req.get("weight", 1.0)),
                    mode="requires",
                    polarity="support",
                    label=str(req.get("statement", f"req_{cand}_{i}"))[:60],
                )
            )
    return FactorGraphSpec(
        variables=[FactorVar(name="H_target", domain=cands)],
        target_var="H_target",
        unary_factors=unary_factors,
        metadata={"ir_family": "auto_requires", "num_clauses": len(unary_factors)},
    )


def build_kleene3_factor_graph(
    grounded_checks: Sequence[Dict[str, Any]],
    *,
    hard_mode: str = "unanimity",
) -> FactorGraphSpec:
    """Compile decomposed sub-claims into a Tropical Kleene-3 (K3) `FactorGraphSpec`.

    Each entry of `grounded_checks` must contain calibrated `(p_F, p_T, p_U)`.
    `hard_mode` selects `"unanimity"` (Logic-LM-style clause intersection) or
    `"kleene3"` (exact hard K3 truth table) when `solve_factor_graph(..., hard_limit=True)`.
    """
    checks = [
        {
            "p_F": float(c["p_F"]),
            "p_T": float(c["p_T"]),
            "p_U": float(c["p_U"]),
            "label": str(c.get("statement", f"chk_{i}"))[:60],
        }
        for i, c in enumerate(grounded_checks)
    ]
    return FactorGraphSpec(
        variables=[FactorVar(name="H_verdict", domain=["True", "False", "Uncertain"])],
        target_var="H_verdict",
        metadata={
            "ir_family": "kleene3_conjunction",
            "checks": checks,
            "hard_mode": hard_mode,
        },
    )


def build_permutation_order_factor_graph(
    entities: Sequence[str],
    pair_factors: Sequence[Tuple[int, int, Tuple[float, float, float]]],
    rank_factors: Sequence[Tuple[int, Sequence[float]]],
    target_rank_probs: Sequence[float],
) -> FactorGraphSpec:
    """Compile linear-ordering clues into an exact permutation `FactorGraphSpec`."""
    ents = list(entities)
    if len(ents) > 6:
        raise ValueError(f"Exact permutation enumeration supports K <= 6 (got {len(ents)})")
    return FactorGraphSpec(
        variables=[FactorVar(name="H_target_entity", domain=ents)],
        target_var="H_target_entity",
        metadata={
            "ir_family": "permutation_order",
            "entities": ents,
            "pair_factors": [(int(a), int(b), tuple(float(x) for x in t)) for a, b, t in pair_factors],
            "rank_factors": [(int(a), [float(x) for x in pr]) for a, pr in rank_factors],
            "target_rank_probs": [float(x) for x in target_rank_probs],
        },
    )
