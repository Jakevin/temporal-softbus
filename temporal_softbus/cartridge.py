"""Data structures and JSON serialization for Temporal SoftBus cartridges."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class SceneBeliefPotential:
    """Soft-IR potential emitted by a single narrative scene for object-belief tracking.

    phys_probs / obs_probs map each location choice (plus "NONE") to a probability in [0, 1].
    """

    scene_idx: int
    text: str
    phys_probs: Dict[str, float]
    obs_probs: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneBeliefPotential":
        return cls(
            scene_idx=int(data["scene_idx"]),
            text=str(data["text"]),
            phys_probs={str(k): float(v) for k, v in data["phys_probs"].items()},
            obs_probs={str(k): float(v) for k, v in data["obs_probs"].items()},
        )


@dataclass
class SuspectSceneClaim:
    """Soft-IR claim extracted from a scene about a suspect.

    Triples p_means / p_motive / p_opp are (p_F, p_T, p_U).
    speaker_is_self in [0, 1] estimates whether this claim originates from the
    suspect's own testimony/alibi (1.0) vs. objective/forensic/witness evidence (0.0).
    """

    scene_idx: int
    suspect: str
    speaker_is_self: float
    p_means: Tuple[float, float, float]
    p_motive: Tuple[float, float, float]
    p_opp: Tuple[float, float, float]
    quote: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_idx": self.scene_idx,
            "suspect": self.suspect,
            "speaker_is_self": self.speaker_is_self,
            "p_means": list(self.p_means),
            "p_motive": list(self.p_motive),
            "p_opp": list(self.p_opp),
            "quote": self.quote,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SuspectSceneClaim":
        return cls(
            scene_idx=int(data["scene_idx"]),
            suspect=str(data["suspect"]),
            speaker_is_self=float(data["speaker_is_self"]),
            p_means=tuple(float(x) for x in data["p_means"]),  # type: ignore[return-value]
            p_motive=tuple(float(x) for x in data["p_motive"]),  # type: ignore[return-value]
            p_opp=tuple(float(x) for x in data["p_opp"]),  # type: ignore[return-value]
            quote=str(data.get("quote", "")),
        )


@dataclass
class CharacterEdge:
    """Chapter-scoped edge in the evolving Character Relationship Graph."""

    chapter_idx: int
    src: str
    dst: str
    relation: str
    confidence: float
    quote: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterEdge":
        return cls(
            chapter_idx=int(data["chapter_idx"]),
            src=str(data["src"]),
            dst=str(data["dst"]),
            relation=str(data["relation"]),
            confidence=float(data["confidence"]),
            quote=str(data.get("quote", "")),
        )


@dataclass
class ChapterCartridge:
    """Hot-swappable narrative cartridge emitted for one chapter/segment."""

    chapter_idx: int
    title: str
    scenes: List[str] = field(default_factory=list)
    edges: List[CharacterEdge] = field(default_factory=list)
    suspect_claims: List[SuspectSceneClaim] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chapter_idx": self.chapter_idx,
            "title": self.title,
            "scenes": list(self.scenes),
            "edges": [e.to_dict() for e in self.edges],
            "suspect_claims": [c.to_dict() for c in self.suspect_claims],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChapterCartridge":
        return cls(
            chapter_idx=int(data["chapter_idx"]),
            title=str(data["title"]),
            scenes=[str(s) for s in data.get("scenes", [])],
            edges=[CharacterEdge.from_dict(e) for e in data.get("edges", [])],
            suspect_claims=[SuspectSceneClaim.from_dict(c) for c in data.get("suspect_claims", [])],
        )


@dataclass
class TeamAllocationPotential:
    """Soft-IR potentials for constraint-satisfaction team allocation (MuSR TA).

    skill_probs[(person, role)] = (p_poor, p_good, p_neutral)
    pair_probs[(p1, p2)]        = (p_clash, p_synergy, p_neutral) where p1 < p2
    """

    people: List[str]
    roles: List[str]
    choices: List[Dict[str, str]]  # each choice maps person -> role
    skill_probs: Dict[str, Tuple[float, float, float]]  # key: "person||role"
    pair_probs: Dict[str, Tuple[float, float, float]]   # key: "p1||p2"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "people": list(self.people),
            "roles": list(self.roles),
            "choices": [dict(c) for c in self.choices],
            "skill_probs": {k: list(v) for k, v in self.skill_probs.items()},
            "pair_probs": {k: list(v) for k, v in self.pair_probs.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TeamAllocationPotential":
        return cls(
            people=[str(x) for x in data["people"]],
            roles=[str(x) for x in data["roles"]],
            choices=[{str(k): str(v) for k, v in c.items()} for c in data["choices"]],
            skill_probs={str(k): tuple(float(x) for x in v) for k, v in data["skill_probs"].items()},  # type: ignore[misc]
            pair_probs={str(k): tuple(float(x) for x in v) for k, v in data["pair_probs"].items()},    # type: ignore[misc]
        )
