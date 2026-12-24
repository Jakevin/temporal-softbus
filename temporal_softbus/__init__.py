"""Temporal SoftBus: Unified Soft-Energy Factor Graphs & Pluggable Cartridges."""

from .cartridge import (
    ChapterCartridge,
    CharacterEdge,
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
)
from .energy_core import (
    hard_sat_team_allocation,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_conspiracy_whodunit,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

__all__ = [
    "SceneBeliefPotential",
    "SuspectSceneClaim",
    "CharacterEdge",
    "ChapterCartridge",
    "TeamAllocationPotential",
    "solve_temporal_epistemic_belief",
    "hard_state_epistemic_belief",
    "solve_unreliable_narrator_whodunit",
    "solve_conspiracy_whodunit",
    "solve_team_allocation_soft_energy",
    "hard_sat_team_allocation",
    "hard_sat_whodunit",
]
