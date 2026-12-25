"""Unit tests for the unified Soft-Factor Graph IR and universal solver."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    build_auto_factor_graph_from_clauses,
    build_kleene3_factor_graph,
    build_permutation_order_factor_graph,
    build_requirement_factor_graph,
    compile_epistemic_to_ir,
    compile_team_allocation_to_ir,
    compile_whodunit_to_ir,
    parse_llm_factor_graph_json,
    solve_factor_graph,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)


def test_epistemic_ir_exact_parity() -> None:
    locs = ["basket", "box", "drawer"]
    scenes = [
        SceneBeliefPotential(0, "s0", {"basket": 0.85, "box": 0.05, "drawer": 0.02, "NONE": 0.08},
                             {"basket": 0.80, "box": 0.05, "drawer": 0.02, "NONE": 0.13}),
        SceneBeliefPotential(1, "s1", {"basket": 0.03, "box": 0.88, "drawer": 0.02, "NONE": 0.07},
                             {"basket": 0.02, "box": 0.03, "drawer": 0.02, "NONE": 0.93}),
        SceneBeliefPotential(2, "s2", {"basket": 0.02, "box": 0.02, "drawer": 0.02, "NONE": 0.94},
                             {"basket": 0.02, "box": 0.02, "drawer": 0.02, "NONE": 0.94}),
    ]
    p_leg, e_leg, _ = solve_temporal_epistemic_belief(
        scenes, locs, lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5
    )
    spec = compile_epistemic_to_ir(
        scenes, locs, lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5
    )
    res = solve_factor_graph(spec)
    assert res.pred_idx == p_leg
    assert res.status == "ok"
    for loc in locs:
        assert abs(res.energies[loc] - e_leg[loc]) < 1e-12, f"{loc}: {res.energies[loc]} vs {e_leg[loc]}"


def test_whodunit_ir_exact_parity() -> None:
    suspects = ["Alice", "Bob", "Carol"]
    claims = [
        SuspectSceneClaim(0, "Alice", 0.0, (0.05, 0.90, 0.05), (0.05, 0.85, 0.10), (0.08, 0.82, 0.10), "c0"),
        SuspectSceneClaim(1, "Alice", 1.0, (0.85, 0.05, 0.10), (0.80, 0.05, 0.15), (0.90, 0.03, 0.07), "c1"),
        SuspectSceneClaim(0, "Bob", 0.0, (0.75, 0.10, 0.15), (0.10, 0.65, 0.25), (0.60, 0.15, 0.25), "c2"),
        SuspectSceneClaim(1, "Carol", 0.0, (0.10, 0.55, 0.35), (0.75, 0.10, 0.15), (0.10, 0.60, 0.30), "c3"),
    ]
    p_leg, e_leg, _ = solve_unreliable_narrator_whodunit(
        suspects, claims, lam_lie_guilty=0.5, lam_lie_innocent=1.8, lam_uniq=1e6, self_discount_weight=0.5
    )
    spec = compile_whodunit_to_ir(
        suspects, claims, lam_lie_guilty=0.5, lam_lie_innocent=1.8, lam_uniq=1e6, self_discount_weight=0.5
    )
    res = solve_factor_graph(spec)
    assert res.pred_idx == p_leg
    assert res.status == "ok"
    for s in suspects:
        assert abs(res.energies[s] - e_leg[s]) < 1e-12, f"{s}: {res.energies[s]} vs {e_leg[s]}"


def test_team_allocation_ir_exact_parity() -> None:
    pot = TeamAllocationPotential(
        people=["P1", "P2", "P3"],
        roles=["A", "B"],
        choices=[
            {"P1": "A", "P2": "A", "P3": "B"},
            {"P1": "A", "P2": "B", "P3": "B"},
            {"P1": "B", "P2": "A", "P3": "A"},
        ],
        skill_probs={
            "P1||A": (0.1, 0.8, 0.1), "P1||B": (0.7, 0.1, 0.2),
            "P2||A": (0.2, 0.7, 0.1), "P2||B": (0.6, 0.2, 0.2),
            "P3||A": (0.8, 0.1, 0.1), "P3||B": (0.1, 0.85, 0.05),
        },
        pair_probs={
            "P1||P2": (0.1, 0.8, 0.1),
            "P1||P3": (0.75, 0.1, 0.15),
            "P2||P3": (0.15, 0.25, 0.60),
        },
    )
    p_leg, e_leg = solve_team_allocation_soft_energy(pot, lam_syn=1.2, lam_skill=0.8, pair_conflict_boost=1.5)
    spec = compile_team_allocation_to_ir(pot, lam_syn=1.2, lam_skill=0.8, pair_conflict_boost=1.5)
    res = solve_factor_graph(spec)
    assert res.pred_idx == p_leg
    assert res.status == "ok"
    for ci in range(len(pot.choices)):
        assert abs(res.energies[str(ci)] - e_leg[ci]) < 1e-12


def test_auto_dsl_soft_recovery_vs_hard_sat_unsat() -> None:
    cands = ["Alpha", "Beta", "Gamma"]
    # Alpha has 3 strong support clauses + 1 noisy contradictory exclude clause.
    # Beta and Gamma have strong exclude clauses.
    clauses = [
        {"candidate": "Alpha", "polarity": "support", "p_F": 0.05, "p_T": 0.90, "p_U": 0.05, "weight": 1.0, "statement": "s1"},
        {"candidate": "Alpha", "polarity": "support", "p_F": 0.08, "p_T": 0.84, "p_U": 0.08, "weight": 1.0, "statement": "s2"},
        {"candidate": "Alpha", "polarity": "exclude", "p_F": 0.35, "p_T": 0.55, "p_U": 0.10, "weight": 1.0, "statement": "noisy"},
        {"candidate": "Beta", "polarity": "exclude", "p_F": 0.05, "p_T": 0.90, "p_U": 0.05, "weight": 1.0, "statement": "e_beta"},
        {"candidate": "Gamma", "polarity": "exclude", "p_F": 0.05, "p_T": 0.90, "p_U": 0.05, "weight": 1.0, "statement": "e_gamma"},
    ]
    spec = build_auto_factor_graph_from_clauses(cands, clauses)
    res_soft = solve_factor_graph(spec, hard_limit=False)
    res_hard = solve_factor_graph(spec, hard_limit=True)
    assert res_soft.pred_value == "Alpha" and res_soft.status == "ok"
    assert res_hard.status == "unsat"


def test_parse_llm_factor_graph_json_and_rejection() -> None:
    cands = ["Elena Vance", "Marcus Holt", "Priya Nair"]
    good = """```json
    {"factors": [
      {"factor_type": "alibi_conflict", "candidate": "Marcus Holt", "polarity": "exclude", "statement": "Camera shows Marcus at the station.", "weight": 1.5},
      {"factor_type": "evidence_support", "candidate": "Elena", "polarity": "support", "statement": "Elena held the vault key.", "weight": 1.0}
    ]}
    ```"""
    parsed, ok = parse_llm_factor_graph_json(good, cands)
    assert ok and len(parsed) == 2
    assert parsed[0]["candidate"] == "Marcus Holt" and parsed[0]["polarity"] == "exclude"
    assert parsed[1]["candidate"] == "Elena Vance" and parsed[1]["polarity"] == "support"

    bad_parsed, bad_ok = parse_llm_factor_graph_json("Sorry, I cannot output JSON.", cands)
    assert not bad_ok and bad_parsed == []
    empty_parsed, empty_ok = parse_llm_factor_graph_json(json.dumps({"factors": [{"candidate": "Nobody"}]}), cands)
    assert not empty_ok and empty_parsed == []

    # Truncated JSON recovery: extracts syntactically complete dicts, ignores partial tail
    trunc = (
        '{"factors": ['
        '{"factor_type": "alibi_conflict", "candidate": "Marcus Holt", "polarity": "exclude", "statement": "Seen on camera at station.", "weight": 1.0},'
        '{"factor_type": "evidence_support", "candidate": "Elena Vance", "polarity": "support", "statement": "Held vault key.", "weight": 1.0},'
        '{"factor_type": "evidence_exc'
    )
    rec, rec_ok = parse_llm_factor_graph_json(trunc, cands)
    assert rec_ok and len(rec) == 2
    assert rec[0]["candidate"] == "Marcus Holt" and rec[1]["candidate"] == "Elena Vance"


def test_parse_option_and_folio_candidates() -> None:
    ta_cands = ["Option A", "Option B", "Option C"]
    ta_json = json.dumps({"factors": [
        {"factor_type": "constraint_match", "candidate": "A", "polarity": "support", "statement": "Leo fits acting well."},
        {"factor_type": "constraint_violation", "candidate": "Option B", "polarity": "exclude", "statement": "Emily dislikes crew."},
        {"factor_type": "constraint_match", "candidate": "Option C: Acting: Rachel, Crew: Leo and Emily", "polarity": "support", "statement": "Rachel matches acting."},
    ]})
    ta_parsed, ta_ok = parse_llm_factor_graph_json(ta_json, ta_cands)
    assert ta_ok and [x["candidate"] for x in ta_parsed] == ["Option A", "Option B", "Option C"]

    folio_cands = ["True", "False", "Uncertain"]
    folio_json = json.dumps({"factors": [
        {"factor_type": "evidence_support", "candidate": "true", "polarity": "support", "statement": "Premises entail conclusion."},
        {"factor_type": "evidence_exclude", "candidate": "False", "polarity": "exclude", "statement": "No direct contradiction."},
        {"factor_type": "evidence_support", "candidate": "Uncertain", "polarity": "support", "statement": "Missing link for Bonnie."},
    ]})
    f_parsed, f_ok = parse_llm_factor_graph_json(folio_json, folio_cands)
    assert f_ok and [x["candidate"] for x in f_parsed] == ["True", "False", "Uncertain"]


def test_requirement_factor_graph_soft_recovery() -> None:
    cands = ["Option A", "Option B", "Option C"]
    grounded = {
        "Option A": [
            {"p_F": 0.05, "p_T": 0.90, "p_U": 0.05, "statement": "r1"},
            {"p_F": 0.05, "p_T": 0.90, "p_U": 0.05, "statement": "r2"},
            {"p_F": 0.52, "p_T": 0.43, "p_U": 0.05, "statement": "noisy_r3"},
        ],
        "Option B": [
            {"p_F": 0.80, "p_T": 0.10, "p_U": 0.10, "statement": "r1"},
            {"p_F": 0.10, "p_T": 0.80, "p_U": 0.10, "statement": "r2"},
            {"p_F": 0.70, "p_T": 0.20, "p_U": 0.10, "statement": "r3"},
        ],
        "Option C": [
            {"p_F": 0.75, "p_T": 0.15, "p_U": 0.10, "statement": "r1"},
            {"p_F": 0.60, "p_T": 0.25, "p_U": 0.15, "statement": "r2"},
            {"p_F": 0.10, "p_T": 0.75, "p_U": 0.15, "statement": "r3"},
        ],
    }
    spec = build_requirement_factor_graph(cands, grounded)
    rs = solve_factor_graph(spec, hard_limit=False)
    rh = solve_factor_graph(spec, hard_limit=True)
    assert rs.pred_value == "Option A" and rs.status == "ok"
    assert rh.status == "unsat"


def test_kleene3_truth_table_and_unanimity_unsat() -> None:
    T = {"p_F": 0.02, "p_T": 0.96, "p_U": 0.02}
    F = {"p_F": 0.96, "p_T": 0.02, "p_U": 0.02}
    U = {"p_F": 0.02, "p_T": 0.02, "p_U": 0.96}
    cases = [
        ([T, T], "True"),
        ([T, F], "False"),
        ([T, U], "Uncertain"),
        ([F, U], "False"),
        ([U, U], "Uncertain"),
    ]
    for checks, expected in cases:
        spec_k3 = build_kleene3_factor_graph(checks, hard_mode="kleene3")
        rh_k3 = solve_factor_graph(spec_k3, hard_limit=True)
        assert rh_k3.pred_value == expected and rh_k3.status == "ok"
        rs = solve_factor_graph(spec_k3, hard_limit=False)
        assert rs.pred_value == expected and rs.status == "ok"

    # Disagreement causes hard unanimity UNSAT while soft K3 remains ok
    spec_u = build_kleene3_factor_graph([T, F], hard_mode="unanimity")
    assert solve_factor_graph(spec_u, hard_limit=True).status == "unsat"
    assert solve_factor_graph(spec_u, hard_limit=False).status == "ok"
    assert solve_factor_graph(spec_u, hard_limit=False).pred_value == "False"


def test_permutation_order_exact() -> None:
    ents = ["gray", "red", "purple", "blue", "black"]
    # True order: black(4) < blue(3) < gray(0) < purple(2) < red(1)
    pairs = [
        (4, 3, (0.04, 0.92, 0.04)),  # black < blue
        (3, 0, (0.05, 0.90, 0.05)),  # blue < gray
        (0, 1, (0.05, 0.90, 0.05)),  # gray < red
    ]
    ranks = [(2, [0.02, 0.02, 0.02, 0.92, 0.02])]  # purple == index 3 (4th)
    spec = build_permutation_order_factor_graph(ents, pairs, ranks, [0.96, 0.01, 0.01, 0.01, 0.01])
    assert solve_factor_graph(spec, hard_limit=False).pred_value == "black"
    assert solve_factor_graph(spec, hard_limit=True).pred_value == "black"
    assert solve_factor_graph(spec, hard_limit=True).status == "ok"


def test_permutation_order_soft_recovery_vs_unsat() -> None:
    ents = ["gray", "red", "purple", "blue", "black"]
    ranks = [(2, [0.02, 0.02, 0.02, 0.92, 0.02])]
    # Add one noisy conflicting edge (red < black with moderate confidence): Hard -> UNSAT, Soft -> recovers "black"!
    noisy_pairs = [
        (4, 3, (0.03, 0.94, 0.03)),
        (3, 0, (0.03, 0.94, 0.03)),
        (0, 1, (0.03, 0.94, 0.03)),
        (1, 4, (0.35, 0.60, 0.05)),
    ]
    spec_noisy = build_permutation_order_factor_graph(ents, noisy_pairs, ranks, [0.96, 0.01, 0.01, 0.01, 0.01])
    assert solve_factor_graph(spec_noisy, hard_limit=True).status == "unsat"
    res_soft = solve_factor_graph(spec_noisy, hard_limit=False)
    assert res_soft.status == "ok" and res_soft.pred_value == "black"



