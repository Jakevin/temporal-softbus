"""Exact Temporal Epistemic & Unreliable-Narrator Soft-Energy solvers.

Strictly generalizes SoftBus v1 (softbus/energy_solver.py), which corresponds to
the special case T=1 (single static snapshot) and r_s=1 (fully reliable speakers).
Pure Python + NumPy (no MLX/PyTorch dependency).
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .cartridge import (
    CharacterEdge,
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
)


def _nll(prob: float, eps: float = 1e-4) -> float:
    return float(-math.log(max(float(prob), 0.0) + eps))


def _norm_triple(triple: Tuple[float, float, float]) -> Tuple[float, float, float]:
    pF, pT, pU = (max(float(triple[0]), 0.0), max(float(triple[1]), 0.0), max(float(triple[2]), 0.0))
    s = pF + pT + pU
    if s <= 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (pF / s, pT / s, pU / s)


def _unary_log_odds_costs(triple: Tuple[float, float, float], eps: float = 1e-4) -> Tuple[float, float]:
    """Return shifted (cost_if_False, cost_if_True) >= 0 with min == 0.

    Matches softbus/energy_solver.py so neutral U=(0,0,1) contributes (0, 0).
    """
    pF, pT, pU = _norm_triple(triple)
    c0 = -math.log(max(pF + 0.5 * pU, eps))
    c1 = -math.log(max(pT + 0.5 * pU, eps))
    m = min(c0, c1)
    return (c0 - m, c1 - m)


def _normalize_loc_probs(probs: Dict[str, float], locations: Sequence[str]) -> Dict[str, float]:
    out = {loc: max(float(probs.get(loc, 0.0)), 0.0) for loc in locations}
    out["NONE"] = max(float(probs.get("NONE", 0.0)), 0.0)
    s = sum(out.values())
    if s <= 1e-12:
        u = 1.0 / float(len(locations) + 1)
        return {k: u for k in out}
    return {k: v / s for k, v in out.items()}


# ---------------------------------------------------------------------------
# Solver A: Temporal Epistemic Belief Tracking (Viterbi min-sum DP)
# ---------------------------------------------------------------------------

def solve_temporal_epistemic_belief(
    scenes: Sequence[SceneBeliefPotential],
    locations: Sequence[str],
    lam_move: float = 0.2,
    lam_obs: float = 0.2,
    lam_phys: float = 1.5,
    lam_init: float = 1.5,
    obs_bias: float = 0.0,
    move_bias: float = 0.0,
    eps: float = 1e-4,
) -> Tuple[int, Dict[str, float], List[Dict[str, Any]]]:
    """Exact min-sum DP over joint latent state (x_t, b_t) in L x L.

    x_t: physical location of the queried object after scene t.
    b_t: queried agent's epistemic belief about the object's location after scene t.

    Returns (pred_idx, hypothesis_energies, best_trajectory).
    """
    locs = list(locations)
    L = len(locs)
    if L == 0:
        raise ValueError("locations must be non-empty")
    if not scenes:
        energies = {loc: 0.0 for loc in locs}
        return 0, energies, []

    T = len(scenes)
    norm_phys = [_normalize_loc_probs(sc.phys_probs, locs) for sc in scenes]
    norm_obs = [_normalize_loc_probs(sc.obs_probs, locs) for sc in scenes]

    # dp[t][xi][bi] = minimum energy up to scene t ending at (locs[xi], locs[bi])
    INF = 1e18
    dp: List[List[List[float]]] = [[[INF] * L for _ in range(L)] for _ in range(T)]
    back: List[List[List[Tuple[int, int, int, int] | None]]] = [
        [[None] * L for _ in range(L)] for _ in range(T)
    ]

    # Virtual prior at t = -1: uniform over shared initial locations (x_{-1} == b_{-1}).
    # At t_init (first scene where the object actually appears), add lam_init if xi != bi
    # to reflect shared initial awareness of the object's starting placement; subsequent
    # scenes t > t_init keep fully decoupled (m_t, o_t) transitions so unseen moves preserve
    # false beliefs.
    t_init = next((t for t in range(T) if norm_phys[t]["NONE"] < 0.90), 0)
    prior_dp: List[List[float]] = [
        [0.0 if xi == bi else lam_phys for bi in range(L)] for xi in range(L)
    ]

    # t = 0..T-1: unified factorized min-sum transition over (m_t, o_t) in {0, 1}^2
    for t in range(T):
        prev_dp = prior_dp if t == 0 else dp[t - 1]
        pt = norm_phys[t]
        ot = norm_obs[t]
        c_m0 = _nll(pt["NONE"], eps)
        c_o0 = _nll(ot["NONE"], eps)
        c_m1 = [_nll(pt[loc], eps) + lam_move - move_bias for loc in locs]
        c_o1 = [_nll(ot[loc], eps) + lam_obs - obs_bias for loc in locs]

        # Precompute best previous states for fast exact O(L^2) transitions:
        # 1) m=0, o=0: stays at (xi, bi)
        # 2) m=1, o=0: jumps x from any xp -> xi, keeps b = bi
        # 3) m=0, o=1: keeps x = xi, jumps b from any bp -> bi
        # 4) m=1, o=1: jumps from any (xp, bp) -> (xi, bi)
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
                align_pen = lam_phys if xi != bi else 0.0
                init_pen = (lam_init if xi != bi else 0.0) if t == t_init else 0.0

                # Option (m=0, o=0)
                cand_00 = (prev_dp[xi][bi] + c_m0 + c_o0 + init_pen, (xi, bi, 0, 0))
                # Option (m=1, o=0)
                prev_val, prev_x = best_any_x_for_b[bi]
                cand_10 = (prev_val + c_m1[xi] + c_o0 + init_pen, (prev_x, bi, 1, 0))
                # Option (m=0, o=1)
                prev_val_b, prev_b = best_any_b_for_x[xi]
                cand_01 = (prev_val_b + c_m0 + c_o1[bi] + align_pen + init_pen, (xi, prev_b, 0, 1))
                # Option (m=1, o=1)
                cand_11 = (
                    best_any_val + c_m1[xi] + c_o1[bi] + align_pen + init_pen,
                    (best_any_pair[0], best_any_pair[1], 1, 1),
                )

                best_e, best_info = min(cand_00, cand_10, cand_01, cand_11, key=lambda item: item[0])
                dp[t][xi][bi] = best_e
                back[t][xi][bi] = best_info

    # Final hypothesis energy E*(H = ell) = min_{x_T} DP[T-1, x_T, ell]
    energies: Dict[str, float] = {}
    best_x_for_b: Dict[int, int] = {}
    for bi, b_loc in enumerate(locs):
        best_val, best_xi = min((dp[T - 1][xi][bi], xi) for xi in range(L))
        energies[b_loc] = float(best_val)
        best_x_for_b[bi] = best_xi

    pred_idx = min(range(L), key=lambda bi: energies[locs[bi]])

    # Reconstruct MAP trajectory for the winning belief state
    traj: List[Dict[str, Any]] = []
    cur_x, cur_b = best_x_for_b[pred_idx], pred_idx
    for t in range(T - 1, -1, -1):
        info = back[t][cur_x][cur_b]
        if info is None:
            m_ev, o_ev = 1, 1
            prev_x, prev_b = cur_x, cur_b
        else:
            prev_x, prev_b, m_ev, o_ev = info
        traj.append(
            {
                "scene_idx": scenes[t].scene_idx,
                "phys_loc": locs[cur_x],
                "belief_loc": locs[cur_b],
                "move_event": m_ev,
                "obs_event": o_ev,
                "cum_energy": float(dp[t][cur_x][cur_b]),
            }
        )
        cur_x, cur_b = prev_x, prev_b
    traj.reverse()
    return pred_idx, energies, traj


def hard_state_epistemic_belief(
    scenes: Sequence[SceneBeliefPotential],
    locations: Sequence[str],
) -> Tuple[int, bool]:
    """Deterministic Hard-State / Argmax ablation baseline.

    Updates physical state x and belief state b purely via per-scene argmax.
    conflict_flag is True if any observation update disagrees with current physical x
    or if no initial location was emitted.
    """
    locs = list(locations)
    if not scenes:
        return 0, True

    cur_x: str | None = None
    cur_b: str | None = None
    conflict = False

    # Scan t = 0..T-1 so leading filler scenes (NONE) do not corrupt initialization.
    for sc in scenes:
        pt = _normalize_loc_probs(sc.phys_probs, locs)
        ot = _normalize_loc_probs(sc.obs_probs, locs)
        p_arg = max(pt.items(), key=lambda kv: kv[1])[0]
        o_arg = max(ot.items(), key=lambda kv: kv[1])[0]
        if p_arg != "NONE":
            cur_x = p_arg
            if cur_b is None:
                cur_b = p_arg
        if o_arg != "NONE":
            if cur_x is not None and o_arg != cur_x:
                conflict = True
            cur_b = o_arg

    if cur_b is None:
        cur_b = max(locs, key=lambda loc: _normalize_loc_probs(scenes[0].obs_probs, locs)[loc])
        conflict = True
    return locs.index(cur_b), conflict


# ---------------------------------------------------------------------------
# Solver B: Unreliable-Narrator Whodunit Soft-Energy Solver
# ---------------------------------------------------------------------------

def _precompute_suspect_assignments(
    suspect: str,
    claims: Sequence[SuspectSceneClaim],
    lam_lie: float,
    self_discount_weight: float,
    eps: float,
) -> Dict[Tuple[int, int, int, int], float]:
    """Compute exact factor energy for all (M_s, V_s, O_s, r_s) in {0, 1}^4."""
    s_claims = [c for c in claims if c.suspect == suspect]
    out: Dict[Tuple[int, int, int, int], float] = {}

    for M in (0, 1):
        for V in (0, 1):
            for O in (0, 1):
                for r_s in (0, 1):
                    e = lam_lie if r_s == 0 else 0.0
                    for cl in s_claims:
                        w_self = min(max(float(cl.speaker_is_self), 0.0), 1.0)
                        w_obj = 1.0 - w_self
                        w_eff = w_obj + w_self * (1.0 if r_s == 1 else (1.0 - self_discount_weight))
                        if w_eff <= 0.0:
                            continue
                        cm = _unary_log_odds_costs(cl.p_means, eps)[M]
                        cv = _unary_log_odds_costs(cl.p_motive, eps)[V]
                        co = _unary_log_odds_costs(cl.p_opp, eps)[O]
                        e += w_eff * (cm + cv + co)
                    out[(M, V, O, r_s)] = float(e)
    return out


def solve_unreliable_narrator_whodunit(
    suspects: Sequence[str],
    claims: Sequence[SuspectSceneClaim],
    lam_lie_guilty: float = 0.6,
    lam_lie_innocent: float = 1.8,
    lam_uniq: float = 1e6,
    self_discount_weight: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[int, Dict[str, float], Dict[str, Any]]:
    """Exact minimum energy over (M_s, V_s, O_s, r_s) in {0, 1}^4 for every suspect.

    Given candidate culprit H = h:
      - h must satisfy M_h=V_h=O_h=1, paying lam_lie_guilty if r_h=0.
      - each non-culprit s != h may take any (M_s, V_s, O_s, r_s), paying lam_lie_innocent
        if r_s=0 and +lam_uniq if M_s=V_s=O_s=1.
    Complexity is O(|S|^2 * 16), exact and typically < 0.2 ms.
    """
    sus_list = list(suspects)
    if not sus_list:
        raise ValueError("suspects must be non-empty")

    guilty_tables: Dict[str, Dict[Tuple[int, int, int, int], float]] = {}
    innocent_tables: Dict[str, Dict[Tuple[int, int, int, int], float]] = {}
    for s in sus_list:
        guilty_tables[s] = _precompute_suspect_assignments(
            s, claims, lam_lie_guilty, self_discount_weight, eps
        )
        innocent_tables[s] = _precompute_suspect_assignments(
            s, claims, lam_lie_innocent, self_discount_weight, eps
        )

    # Best energy & state when s is guilty vs. innocent
    best_as_guilty: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {}
    best_as_innocent: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {}
    for s in sus_list:
        # Guilty must have (M, V, O) == (1, 1, 1); choose optimal r_s in {0, 1}
        g_opts = [(guilty_tables[s][(1, 1, 1, r)], (1, 1, 1, r)) for r in (0, 1)]
        best_as_guilty[s] = min(g_opts, key=lambda x: x[0])

        # Innocent can take any (M, V, O, r_s); add lam_uniq if (1, 1, 1)
        i_opts = []
        for state, val in innocent_tables[s].items():
            pen = lam_uniq if (state[0] == 1 and state[1] == 1 and state[2] == 1) else 0.0
            i_opts.append((val + pen, state))
        best_as_innocent[s] = min(i_opts, key=lambda x: x[0])

    total_innocent = sum(best_as_innocent[s][0] for s in sus_list)
    energies: Dict[str, float] = {}
    per_hyp_states: Dict[str, Dict[str, Dict[str, int]]] = {}

    for h in sus_list:
        # Exact factorization: E*(H=h) = E_guilty*(h) + sum_{s != h} E_innocent*(s)
        energies[h] = float(total_innocent - best_as_innocent[h][0] + best_as_guilty[h][0])
        st_map: Dict[str, Dict[str, int]] = {}
        for s in sus_list:
            m, v, o, r = best_as_guilty[s][1] if s == h else best_as_innocent[s][1]
            st_map[s] = {"M": m, "V": v, "O": o, "r_s": r}
        per_hyp_states[h] = st_map

    pred_idx = min(range(len(sus_list)), key=lambda i: energies[sus_list[i]])
    winner = sus_list[pred_idx]

    # Collect auditable top evidence quotes per suspect
    top_evidence: Dict[str, List[Dict[str, Any]]] = {}
    for s in sus_list:
        scored = []
        for cl in claims:
            if cl.suspect != s:
                continue
            cm = _unary_log_odds_costs(cl.p_means, eps)
            cv = _unary_log_odds_costs(cl.p_motive, eps)
            co = _unary_log_odds_costs(cl.p_opp, eps)
            # Positive score = supports guilt (M=V=O=1); negative = exonerating
            delta = (cm[0] - cm[1]) + (cv[0] - cv[1]) + (co[0] - co[1])
            scored.append(
                {
                    "scene_idx": cl.scene_idx,
                    "speaker_is_self": round(cl.speaker_is_self, 3),
                    "guilt_log_odds": round(delta, 3),
                    "p_means": [round(x, 3) for x in _norm_triple(cl.p_means)],
                    "p_motive": [round(x, 3) for x in _norm_triple(cl.p_motive)],
                    "p_opp": [round(x, 3) for x in _norm_triple(cl.p_opp)],
                    "quote": cl.quote[:240],
                }
            )
        scored.sort(key=lambda d: abs(d["guilt_log_odds"]), reverse=True)
        top_evidence[s] = scored[:3]

    # Per-suspect reliability diagnostic under winner hypothesis & as-guilty hypothesis
    diagnostics = {
        "winner": winner,
        "inferred_states_under_winner": per_hyp_states[winner],
        "r_as_guilty": {s: best_as_guilty[s][1][3] for s in sus_list},
        "delta_energy_guilty_vs_innocent": {
            s: float(best_as_guilty[s][0] - best_as_innocent[s][0]) for s in sus_list
        },
        "num_claims_per_suspect": {s: sum(1 for c in claims if c.suspect == s) for s in sus_list},
        "top_evidence": top_evidence,
    }
    return pred_idx, energies, diagnostics


def hard_sat_whodunit(
    suspects: Sequence[str],
    claims: Sequence[SuspectSceneClaim],
) -> Tuple[int, str]:
    """Hard-SAT ablation: r_s == 1 (zero lie tolerance), hard argmax T/F/U.

    A suspect is SAT iff they have ZERO hard-F claims across (means, motive, opp).
    Returns (pred_idx, status) where status is 'sat_unique', 'sat_tie', or 'unsat'.
    """
    sus_list = list(suspects)
    sat_candidates: List[int] = []
    t_scores: List[int] = []
    f_counts: List[int] = []

    for i, s in enumerate(sus_list):
        f_cnt = 0
        t_cnt = 0
        for cl in claims:
            if cl.suspect != s:
                continue
            for triple in (cl.p_means, cl.p_motive, cl.p_opp):
                pF, pT, pU = _norm_triple(triple)
                if pF >= pT and pF >= pU:
                    f_cnt += 1
                elif pT >= pF and pT >= pU:
                    t_cnt += 1
        t_scores.append(t_cnt)
        f_counts.append(f_cnt)
        if f_cnt == 0:
            sat_candidates.append(i)

    if len(sat_candidates) == 1:
        return sat_candidates[0], "sat_unique"
    if len(sat_candidates) > 1:
        best = max(sat_candidates, key=lambda idx: (t_scores[idx], -idx))
        return best, "sat_tie"
    # UNSAT fallback: pick suspect with fewest F conflicts, breaking ties by most T
    best = min(range(len(sus_list)), key=lambda idx: (f_counts[idx], -t_scores[idx], idx))
    return best, "unsat"


# ---------------------------------------------------------------------------
# Solver C: Per-Scene Lie + Recency + Conspiracy Pair (k=1 vs k=2) Solver
# ---------------------------------------------------------------------------

def _per_claim_suspect_energy(
    s_claims: Sequence[SuspectSceneClaim],
    M: int,
    V: int,
    O: int,
    lam_lie_per_claim: float,
    self_discount_weight: float,
    recency_gamma: float,
    max_chapter: int,
    normalize_by_sqrt_n: bool,
    eps: float,
) -> Tuple[float, int, int]:
    """Exact energy for suspect state (M, V, O) with independent per-scene lie r_{s,t} in {0, 1}.

    Returns (energy, n_lies_inferred, n_self_claims).
    """
    n_c = len(s_claims)
    norm_factor = (1.0 / math.sqrt(float(max(n_c, 1)))) if normalize_by_sqrt_n else 1.0
    total = 0.0
    n_lies = 0
    n_self = 0

    for cl in s_claims:
        ch = int(cl.scene_idx) // 100
        dt = max(0, max_chapter - ch)
        w_rec = float(recency_gamma) ** dt
        w_self = min(max(float(cl.speaker_is_self), 0.0), 1.0)
        w_obj = 1.0 - w_self

        cm = _unary_log_odds_costs(cl.p_means, eps)[M]
        cv = _unary_log_odds_costs(cl.p_motive, eps)[V]
        co = _unary_log_odds_costs(cl.p_opp, eps)[O]
        raw_cost = cm + cv + co

        # Objective portion always counts; self-testimony chooses r_{s,t} in {0, 1}
        e_truth = (w_obj + w_self) * raw_cost
        e_lie = (w_obj + (1.0 - self_discount_weight) * w_self) * raw_cost + lam_lie_per_claim * w_self

        if w_self >= 0.5:
            n_self += 1
            if e_lie < e_truth - 1e-12:
                n_lies += 1
                total += w_rec * e_lie
            else:
                total += w_rec * e_truth
        else:
            total += w_rec * min(e_truth, e_lie)

    return float(total * norm_factor), n_lies, n_self


def _collusion_edge_strength(
    h1: str,
    h2: str,
    edges: Optional[Sequence[CharacterEdge]],
) -> float:
    """Return collusion indicator in [0, 1] from suspicious/alibi/hostile-shift edges."""
    if not edges:
        return 0.0
    pair_key = (min(h1, h2), max(h1, h2))
    rel_set = set()
    best_conf = 0.0
    for e in edges:
        k = (min(e.src, e.dst), max(e.src, e.dst))
        if k != pair_key:
            continue
        rel_set.add(e.relation)
        if e.relation in ("secret_or_suspicious", "alibi_or_witness", "financial_or_inheritance_motive"):
            best_conf = max(best_conf, float(e.confidence))
    # Classic mystery trope: conflict AND alibi/secret between the same pair (staged quarrel!)
    if "conflict_or_hostile" in rel_set and ("alibi_or_witness" in rel_set or "secret_or_suspicious" in rel_set):
        return max(best_conf, 0.9)
    return best_conf


def solve_conspiracy_whodunit(
    suspects: Sequence[str],
    claims: Sequence[SuspectSceneClaim],
    edges: Optional[Sequence[CharacterEdge]] = None,
    lam_lie_per_claim: float = 0.6,
    lam_lie_innocent_mult: float = 2.5,
    self_discount_weight: float = 0.5,
    recency_gamma: float = 0.95,
    normalize_by_sqrt_n: bool = True,
    lam_pair_penalty: float = 0.8,
    collusion_edge_bonus: float = 0.6,
    eps: float = 1e-4,
) -> Dict[str, Any]:
    """Exact joint k=1 (single culprit) vs. k=2 (conspiracy pair) Soft-Energy solver.

    Key upgrades over Gate 0 solve_unreliable_narrator_whodunit:
      1. Per-scene independent lie variable r_{s,t} in {0, 1} (prevents saturating r_s=0 on long novels).
      2. Causal temporal recency weight gamma^(T_max - ch).
      3. Optional 1/sqrt(n_claims_s) stabilization so high-mention protagonists don't dominate.
      4. Distributed MMO conspiracy hypothesis H={h1, h2}: (M1|M2)=1 & (V1|V2)=1 & (O1|O2)=1
         with parsimony prior lam_pair_penalty and Character-Graph collusion bonus.
    """
    sus_list = list(suspects)
    if len(sus_list) < 2:
        raise ValueError("solve_conspiracy_whodunit requires at least 2 suspects")

    claims_by_s: Dict[str, List[SuspectSceneClaim]] = {s: [] for s in sus_list}
    max_ch = 0
    for cl in claims:
        if cl.suspect in claims_by_s:
            claims_by_s[cl.suspect].append(cl)
        max_ch = max(max_ch, int(cl.scene_idx) // 100)

    # Precompute all 8 (M, V, O) states under guilty vs innocent lie penalties
    g_table: Dict[str, Dict[Tuple[int, int, int], Tuple[float, int, int]]] = {}
    i_table: Dict[str, Dict[Tuple[int, int, int], Tuple[float, int, int]]] = {}
    for s in sus_list:
        g_table[s] = {}
        i_table[s] = {}
        for M in (0, 1):
            for V in (0, 1):
                for O in (0, 1):
                    g_table[s][(M, V, O)] = _per_claim_suspect_energy(
                        claims_by_s[s], M, V, O,
                        lam_lie_per_claim, self_discount_weight,
                        recency_gamma, max_ch, normalize_by_sqrt_n, eps,
                    )
                    i_table[s][(M, V, O)] = _per_claim_suspect_energy(
                        claims_by_s[s], M, V, O,
                        lam_lie_per_claim * lam_lie_innocent_mult, self_discount_weight,
                        recency_gamma, max_ch, normalize_by_sqrt_n, eps,
                    )

    # Best innocent energy (M+V+O <= 2) per suspect
    best_inn: Dict[str, Tuple[float, Tuple[int, int, int]]] = {}
    for s in sus_list:
        opts = [(val[0], st) for st, val in i_table[s].items() if sum(st) <= 2]
        best_inn[s] = min(opts, key=lambda x: x[0])
    total_inn = sum(best_inn[s][0] for s in sus_list)

    # 1) Single-culprit hypotheses H = {h}
    single_energies: Dict[str, float] = {}
    lie_rates_as_guilty: Dict[str, float] = {}
    for h in sus_list:
        eh_g, nl, ns = g_table[h][(1, 1, 1)]
        single_energies[h] = float(total_inn - best_inn[h][0] + eh_g)
        lie_rates_as_guilty[h] = round(float(nl) / float(max(ns, 1)), 3)

    single_ranked = sorted(sus_list, key=lambda s: single_energies[s])

    # 2) Pairwise conspiracy hypotheses H = {h1, h2} with distributed MMO
    pair_energies: Dict[Tuple[str, str], float] = {}
    pair_collusion: Dict[Tuple[str, str], float] = {}
    pair_states: Dict[Tuple[str, str], Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {}

    all_mvo = [(M, V, O) for M in (0, 1) for V in (0, 1) for O in (0, 1)]
    for h1, h2 in combinations(sus_list, 2):
        # Require distributed coverage (M1|M2)=1, (V1|V2)=1, (O1|O2)=1
        best_pair_e = 1e18
        best_st = ((1, 1, 1), (1, 1, 1))
        for st1 in all_mvo:
            for st2 in all_mvo:
                if (st1[0] | st2[0]) == 1 and (st1[1] | st2[1]) == 1 and (st1[2] | st2[2]) == 1:
                    ep = g_table[h1][st1][0] + g_table[h2][st2][0]
                    if ep < best_pair_e:
                        best_pair_e = ep
                        best_st = (st1, st2)
        coll = _collusion_edge_strength(h1, h2, edges)
        e_tot = (
            total_inn
            - best_inn[h1][0]
            - best_inn[h2][0]
            + best_pair_e
            + lam_pair_penalty
            - collusion_edge_bonus * coll
        )
        pair_energies[(h1, h2)] = float(e_tot)
        pair_collusion[(h1, h2)] = round(coll, 3)
        pair_states[(h1, h2)] = best_st

    pair_ranked = sorted(pair_energies.keys(), key=lambda p: pair_energies[p])
    best_single = single_ranked[0]
    best_pair = pair_ranked[0]
    best_hyp = (
        {"k": 1, "culprits": [best_single], "energy": round(single_energies[best_single], 3)}
        if single_energies[best_single] <= pair_energies[best_pair]
        else {"k": 2, "culprits": list(best_pair), "energy": round(pair_energies[best_pair], 3)}
    )

    return {
        "best_hypothesis": best_hyp,
        "single_ranking": [
            {"suspect": s, "energy": round(single_energies[s], 3), "lie_rate": lie_rates_as_guilty[s]}
            for s in single_ranked
        ],
        "pair_ranking": [
            {
                "pair": list(p),
                "energy": round(pair_energies[p], 3),
                "collusion": pair_collusion[p],
                "roles": {
                    p[0]: {"M": pair_states[p][0][0], "V": pair_states[p][0][1], "O": pair_states[p][0][2]},
                    p[1]: {"M": pair_states[p][1][0], "V": pair_states[p][1][1], "O": pair_states[p][1][2]},
                },
            }
            for p in pair_ranked[:10]
        ],
        "lie_rates_as_guilty": lie_rates_as_guilty,
    }


# ---------------------------------------------------------------------------
# Solver D: Team-Allocation Constraint-Satisfaction Soft-Energy Solver
# ---------------------------------------------------------------------------

def solve_team_allocation_soft_energy(
    pot: TeamAllocationPotential,
    lam_syn: float = 1.0,
    lam_skill: float = 1.0,
    pair_conflict_boost: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[int, Dict[int, float]]:
    """Evaluate exact Soft-Energy over each candidate team assignment H in pot.choices.

    E(H) = lam_skill * sum_{(p, r) in H} c_good(p, r)
         + lam_syn   * sum_{{p1, p2} same role in H} c_synergy(p1, p2)
         + lam_syn   * pair_conflict_boost * sum_{{p1, p2} diff role in H} c_clash(p1, p2)

    Note that assigning a clashing pair to the same role incurs high c_synergy penalty;
    assigning a synergistic pair to the same role gives low c_synergy cost.
    Uses the exact same shifted negative log-odds unary cost as SoftBus v1/v2.
    """
    energies: Dict[int, float] = {}
    for ci, assign in enumerate(pot.choices):
        e = 0.0
        for p, r in assign.items():
            key = f"{p}||{r}"
            if key in pot.skill_probs:
                _, c_good = _unary_log_odds_costs(pot.skill_probs[key], eps)
                e += lam_skill * c_good

        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            pk = f"{p1}||{p2}"
            if pk not in pot.pair_probs:
                continue
            c_clash, c_syn = _unary_log_odds_costs(pot.pair_probs[pk], eps)
            if assign[p1] == assign[p2]:
                e += lam_syn * c_syn
            else:
                e += lam_syn * pair_conflict_boost * c_clash
        energies[ci] = float(e)

    pred_idx = min(range(len(pot.choices)), key=lambda i: energies[i])
    return pred_idx, energies


def hard_sat_team_allocation(
    pot: TeamAllocationPotential,
) -> Tuple[int, str]:
    """Hard-SAT ablation: argmax (poor/good/neutral) & (clash/synergy/neutral), 0 tolerance."""
    sat_idxs: List[int] = []
    viol_counts: List[int] = []
    pos_counts: List[int] = []

    for ci, assign in enumerate(pot.choices):
        viols = 0
        poss = 0
        for p, r in assign.items():
            key = f"{p}||{r}"
            if key in pot.skill_probs:
                pF, pT, pU = _norm_triple(pot.skill_probs[key])
                if pF >= pT and pF >= pU:
                    viols += 1
                elif pT >= pF and pT >= pU:
                    poss += 1
        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            pk = f"{p1}||{p2}"
            if pk not in pot.pair_probs:
                continue
            pF, pT, pU = _norm_triple(pot.pair_probs[pk])
            if assign[p1] == assign[p2]:
                if pF >= pT and pF >= pU:
                    viols += 1
                elif pT >= pF and pT >= pU:
                    poss += 1
            else:
                if pT >= pF and pT >= pU:
                    viols += 1
        viol_counts.append(viols)
        pos_counts.append(poss)
        if viols == 0:
            sat_idxs.append(ci)

    if len(sat_idxs) == 1:
        return sat_idxs[0], "sat_unique"
    if len(sat_idxs) > 1:
        best = max(sat_idxs, key=lambda i: (pos_counts[i], -i))
        return best, "sat_tie"
    best = min(range(len(pot.choices)), key=lambda i: (viol_counts[i], -pos_counts[i], i))
    return best, "unsat"
