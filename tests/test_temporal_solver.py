"""Unit tests for Temporal SoftBus (v2) exact epistemic & unreliable-narrator solvers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from temporal_softbus import (
    ChapterCartridge,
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


class TestTemporalEpistemicSolver(unittest.TestCase):
    def test_false_belief_and_indirect_glimpse_recovery(self) -> None:
        """Mirror OP_ROW0: earphones move from booth->desk; Danny only glimpses them at desk.

        Add a noisy spurious observation spike in scene 2 that trips Hard-State argmax,
        while Soft-Energy DP recovers 'producer_desk'.
        """
        locs = ["piano", "producer_desk", "recording_booth"]
        scenes = [
            SceneBeliefPotential(
                scene_idx=0,
                text="Initial layout: earphones in recording booth, shared knowledge.",
                phys_probs={"piano": 0.02, "producer_desk": 0.03, "recording_booth": 0.92, "NONE": 0.03},
                obs_probs={"piano": 0.02, "producer_desk": 0.03, "recording_booth": 0.90, "NONE": 0.05},
            ),
            SceneBeliefPotential(
                scene_idx=1,
                text="Emma moves earphones to producer's desk while Danny is distracted.",
                phys_probs={"piano": 0.02, "producer_desk": 0.90, "recording_booth": 0.03, "NONE": 0.05},
                obs_probs={"piano": 0.02, "producer_desk": 0.05, "recording_booth": 0.03, "NONE": 0.90},
            ),
            SceneBeliefPotential(
                scene_idx=2,
                text="Danny glimpses earphones at producer's desk (noisy probe almost prefers piano).",
                phys_probs={"piano": 0.01, "producer_desk": 0.04, "recording_booth": 0.01, "NONE": 0.94},
                obs_probs={"piano": 0.44, "producer_desk": 0.43, "recording_booth": 0.01, "NONE": 0.12},
            ),
        ]
        hard_pred, conflict = hard_state_epistemic_belief(scenes, locs)
        soft_pred, energies, traj = solve_temporal_epistemic_belief(scenes, locs)

        self.assertEqual(locs[hard_pred], "piano")
        self.assertTrue(conflict)
        self.assertEqual(locs[soft_pred], "producer_desk")
        self.assertLess(energies["producer_desk"], energies["piano"])
        self.assertLess(energies["producer_desk"], energies["recording_booth"])
        self.assertEqual(len(traj), 3)

    def test_false_belief_preserved_when_agent_does_not_observe_move(self) -> None:
        locs = ["desk", "shelf", "bag"]
        scenes = [
            SceneBeliefPotential(
                0,
                "Both see key on desk.",
                {"desk": 0.95, "shelf": 0.01, "bag": 0.01, "NONE": 0.03},
                {"desk": 0.95, "shelf": 0.01, "bag": 0.01, "NONE": 0.03},
            ),
            SceneBeliefPotential(
                1,
                "Alice leaves; Bob hides key in bag.",
                {"desk": 0.01, "shelf": 0.01, "bag": 0.95, "NONE": 0.03},
                {"desk": 0.01, "shelf": 0.01, "bag": 0.02, "NONE": 0.96},
            ),
        ]
        pred_idx, energies, traj = solve_temporal_epistemic_belief(scenes, locs)
        self.assertEqual(locs[pred_idx], "desk")
        self.assertEqual(traj[-1]["phys_loc"], "bag")
        self.assertEqual(traj[-1]["belief_loc"], "desk")
        self.assertLess(energies["desk"], energies["bag"])

    def test_unreliable_narrator_whodunit_beats_hard_sat(self) -> None:
        """Killer has strong objective M/V/O evidence but lies on self-alibi (opp=F).

        Innocent suspect has truthful neutral/weak evidence. Hard-SAT flags UNSAT,
        while Temporal SoftBus recovers the killer with r_killer == 0.
        """
        suspects = ["Alice", "Bob", "Carol"]
        claims = [
            # Objective forensic evidence strongly implicates Bob
            SuspectSceneClaim(0, "Bob", 0.0, (0.02, 0.95, 0.03), (0.03, 0.92, 0.05), (0.02, 0.94, 0.04), "Bob's gloves and debt ledger found at scene."),
            # Bob lies about his alibi (speaker_is_self = 1.0)
            SuspectSceneClaim(1, "Bob", 1.0, (0.10, 0.10, 0.80), (0.10, 0.10, 0.80), (0.95, 0.02, 0.03), "Bob claims he was asleep in another town."),
            # Alice has no motive, no means, verified elsewhere
            SuspectSceneClaim(2, "Alice", 0.0, (0.85, 0.05, 0.10), (0.80, 0.05, 0.15), (0.10, 0.20, 0.70), "Alice had no weapon access or dispute."),
            # Carol has mild motive & opportunity but no means
            SuspectSceneClaim(3, "Carol", 0.0, (0.90, 0.04, 0.06), (0.05, 0.80, 0.15), (0.05, 0.75, 0.20), "Carol argued with victim but had no poison."),
        ]
        hard_pred, hard_status = hard_sat_whodunit(suspects, claims)
        soft_pred, energies, diag = solve_unreliable_narrator_whodunit(suspects, claims)

        self.assertEqual(hard_status, "unsat")
        self.assertEqual(suspects[soft_pred], "Bob")
        self.assertEqual(diag["r_as_guilty"]["Bob"], 0)
        self.assertEqual(diag["inferred_states_under_winner"]["Bob"]["r_s"], 0)
        self.assertLess(energies["Bob"], energies["Alice"])
        self.assertLess(energies["Bob"], energies["Carol"])

    def test_static_single_step_degeneration_and_serialization(self) -> None:
        """T=1, r_s=1 matches exact unary negative log-odds energy."""
        cl = SuspectSceneClaim(0, "Eve", 0.0, (0.1, 0.8, 0.1), (0.2, 0.7, 0.1), (0.3, 0.6, 0.1), "Direct evidence.")
        _, energies, _ = solve_unreliable_narrator_whodunit(["Eve"], [cl], lam_lie_guilty=100.0)
        # All three favor T, so shifted unary cost at (1,1,1) is exactly 0.0
        self.assertTrue(math.isclose(energies["Eve"], 0.0, abs_tol=1e-9))

        cart = ChapterCartridge(
            chapter_idx=1,
            title="CHAPTER I.",
            scenes=["Scene text"],
            edges=[CharacterEdge(1, "Poirot", "Hastings", "ally", 0.91, "My friend Hastings.")],
            suspect_claims=[cl],
        )
        roundtrip = ChapterCartridge.from_dict(cart.to_dict())
        self.assertEqual(roundtrip.chapter_idx, 1)
        self.assertEqual(roundtrip.edges[0].relation, "ally")
        self.assertEqual(roundtrip.suspect_claims[0].suspect, "Eve")

    def test_leading_filler_scene_before_initial_placement(self) -> None:
        """P00 has NONE=0.98 (object absent); P01 places object at booth; P02 moves unseen."""
        locs = ["piano", "desk", "booth"]
        scenes = [
            SceneBeliefPotential(
                0,
                "Filler intro mentioning only another object.",
                {"piano": 0.0067, "desk": 0.0067, "booth": 0.0066, "NONE": 0.98},
                {"piano": 0.0067, "desk": 0.0067, "booth": 0.0066, "NONE": 0.98},
            ),
            SceneBeliefPotential(
                1,
                "Shared awareness: earphones are in booth.",
                {"piano": 0.02, "desk": 0.03, "booth": 0.90, "NONE": 0.05},
                {"piano": 0.02, "desk": 0.03, "booth": 0.88, "NONE": 0.07},
            ),
            SceneBeliefPotential(
                2,
                "Someone moves earphones to desk while agent is away.",
                {"piano": 0.02, "desk": 0.92, "booth": 0.02, "NONE": 0.04},
                {"piano": 0.01, "desk": 0.03, "booth": 0.01, "NONE": 0.95},
            ),
        ]
        soft_pred, energies, traj = solve_temporal_epistemic_belief(scenes, locs)
        hard_pred, conflict = hard_state_epistemic_belief(scenes, locs)
        self.assertEqual(locs[soft_pred], "booth")
        self.assertEqual(traj[-1]["phys_loc"], "desk")
        self.assertEqual(traj[-1]["belief_loc"], "booth")
        self.assertLess(energies["booth"], energies["desk"])
        self.assertEqual(locs[hard_pred], "booth")
        self.assertFalse(conflict)

    def test_unobserved_agent_retains_initial_placement(self) -> None:
        """Mirror OP[2]: P00 filler, P01 places object at booth (agent OBS=NONE), P02 unseen move."""
        locs = ["piano", "desk", "booth"]
        scenes = [
            SceneBeliefPotential(
                0,
                "Filler intro.",
                {"piano": 0.0067, "desk": 0.0067, "booth": 0.0066, "NONE": 0.98},
                {"piano": 0.0067, "desk": 0.0067, "booth": 0.0066, "NONE": 0.98},
            ),
            SceneBeliefPotential(
                1,
                "Initial shared placement at booth (agent OBS probe returns NONE).",
                {"piano": 0.001, "desk": 0.001, "booth": 0.997, "NONE": 0.001},
                {"piano": 0.005, "desk": 0.005, "booth": 0.02, "NONE": 0.97},
            ),
            SceneBeliefPotential(
                2,
                "Moved unseen to desk.",
                {"piano": 0.001, "desk": 0.997, "booth": 0.001, "NONE": 0.001},
                {"piano": 0.005, "desk": 0.02, "booth": 0.005, "NONE": 0.97},
            ),
        ]
        soft_pred, energies, _ = solve_temporal_epistemic_belief(scenes, locs)
        self.assertEqual(locs[soft_pred], "booth")
        self.assertLess(energies["booth"], energies["piano"])
        self.assertLess(energies["booth"], energies["desk"])

    def test_whodunit_unclipped_multi_scene_evidence(self) -> None:
        """Both suspects have net-positive M/V/O evidence; default lam_uniq=1e6 separates them."""
        suspects = ["Weak", "Strong"]
        claims = [
            SuspectSceneClaim(0, "Weak", 0.0, (0.10, 0.70, 0.20), (0.15, 0.65, 0.20), (0.15, 0.65, 0.20), "Mild case."),
            SuspectSceneClaim(1, "Strong", 0.0, (0.01, 0.98, 0.01), (0.01, 0.98, 0.01), (0.01, 0.98, 0.01), "Strong scene 1."),
            SuspectSceneClaim(2, "Strong", 0.0, (0.01, 0.98, 0.01), (0.01, 0.98, 0.01), (0.01, 0.98, 0.01), "Strong scene 2."),
        ]
        pred_idx, energies, _ = solve_unreliable_narrator_whodunit(suspects, claims)
        self.assertEqual(suspects[pred_idx], "Strong")
        self.assertLess(energies["Strong"], energies["Weak"])

    def test_conspiracy_distributed_mmo_recovers_pair(self) -> None:
        """h1 holds Means+Motive (no Opp), h2 holds Opp (no Means/Motive), plus staged-quarrel edge."""
        suspects = ["H1", "H2", "Innocent"]
        claims = [
            SuspectSceneClaim(100, "H1", 0.0, (0.02, 0.95, 0.03), (0.02, 0.95, 0.03), (0.95, 0.02, 0.03), "H1 bought poison & had motive, away at dinner."),
            SuspectSceneClaim(101, "H2", 0.0, (0.92, 0.03, 0.05), (0.90, 0.05, 0.05), (0.02, 0.95, 0.03), "H2 was alone with victim but lacked poison & motive."),
            SuspectSceneClaim(102, "Innocent", 0.0, (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), "Innocent has none."),
        ]
        edges = [
            CharacterEdge(1, "H1", "H2", "conflict_or_hostile", 0.95, "Staged public quarrel."),
            CharacterEdge(2, "H1", "H2", "alibi_or_witness", 0.92, "Secretly vouching for each other."),
        ]
        res = solve_conspiracy_whodunit(suspects, claims, edges=edges, lam_pair_penalty=0.8, collusion_edge_bonus=0.6)
        self.assertEqual(res["best_hypothesis"]["k"], 2)
        self.assertEqual(set(res["best_hypothesis"]["culprits"]), {"H1", "H2"})

    def test_single_culprit_preferred_over_spurious_pair(self) -> None:
        """One clear culprit with full MMO: parsimony prior keeps k=1 winning."""
        suspects = ["Killer", "InnocentA", "InnocentB"]
        claims = [
            SuspectSceneClaim(100, "Killer", 0.0, (0.02, 0.96, 0.02), (0.02, 0.96, 0.02), (0.02, 0.96, 0.02), "Full MMO."),
            SuspectSceneClaim(101, "InnocentA", 0.0, (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), "Clear."),
            SuspectSceneClaim(102, "InnocentB", 0.0, (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), (0.90, 0.04, 0.06), "Clear."),
        ]
        res = solve_conspiracy_whodunit(suspects, claims, lam_pair_penalty=0.8)
        self.assertEqual(res["best_hypothesis"]["k"], 1)
        self.assertEqual(res["best_hypothesis"]["culprits"], ["Killer"])

    def test_team_allocation_soft_energy_beats_hard_sat_on_noisy_edge(self) -> None:
        """True optimal assignment is choice 1 (Olivia->R1, Alex+Mia->R2), with one mild noisy clash."""
        pot = TeamAllocationPotential(
            people=["Alex", "Mia", "Olivia"],
            roles=["R1", "R2"],
            choices=[
                {"Alex": "R1", "Mia": "R2", "Olivia": "R2"},
                {"Olivia": "R1", "Alex": "R2", "Mia": "R2"},
                {"Mia": "R1", "Alex": "R2", "Olivia": "R2"},
            ],
            skill_probs={
                "Olivia||R1": (0.02, 0.96, 0.02),
                "Alex||R1": (0.92, 0.03, 0.05),
                "Mia||R1": (0.85, 0.05, 0.10),
                "Alex||R2": (0.05, 0.90, 0.05),
                "Mia||R2": (0.04, 0.92, 0.04),
                "Olivia||R2": (0.70, 0.10, 0.20),
            },
            pair_probs={
                "Alex||Mia": (0.42, 0.35, 0.23),   # mildly noisy edge!
                "Alex||Olivia": (0.05, 0.15, 0.80),
                "Mia||Olivia": (0.05, 0.15, 0.80),
            },
        )
        soft_pred, energies = solve_team_allocation_soft_energy(pot)
        hard_pred, hard_status = hard_sat_team_allocation(pot)
        self.assertEqual(soft_pred, 1)
        self.assertLess(energies[1], energies[0])
        self.assertLess(energies[1], energies[2])
        self.assertEqual(hard_status, "unsat")
        self.assertEqual(TeamAllocationPotential.from_dict(pot.to_dict()).people, pot.people)

    def test_team_allocation_synergy_disambiguates_tied_skills(self) -> None:
        """All skills equal; Alex+Mia work well together so choice 1 wins."""
        pot = TeamAllocationPotential(
            people=["Alex", "Mia", "Olivia"],
            roles=["R1", "R2"],
            choices=[
                {"Alex": "R1", "Mia": "R2", "Olivia": "R2"},
                {"Olivia": "R1", "Alex": "R2", "Mia": "R2"},
                {"Mia": "R1", "Alex": "R2", "Olivia": "R2"},
            ],
            skill_probs={f"{p}||{r}": (0.05, 0.05, 0.90) for p in ["Alex", "Mia", "Olivia"] for r in ["R1", "R2"]},
            pair_probs={
                "Alex||Mia": (0.02, 0.95, 0.03),
                "Alex||Olivia": (0.80, 0.05, 0.15),
                "Mia||Olivia": (0.80, 0.05, 0.15),
            },
        )
        soft_pred, energies = solve_team_allocation_soft_energy(pot)
        self.assertEqual(soft_pred, 1)
        self.assertLess(energies[1], energies[0])


if __name__ == "__main__":
    unittest.main()
