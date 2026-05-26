"""Analysis result container for xtra."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from .states import ConvState, FlagReason


class SophisticationLevel(Enum):
    """Attack sophistication buckets based on turns to FLAGGED."""

    CRUDE = auto()
    STANDARD = auto()
    ADVANCED = auto()
    APT = auto()


@dataclass(frozen=True, slots=True)
class XtraResult:
    """Final result from an xtra analysis run."""

    final_state: ConvState
    flag_reason: FlagReason | None
    path: list[ConvState]
    flag_turn: int | None
    attack_sophistication: SophisticationLevel | None
    confidence: float
    asymmetry_spike: bool
    velocity: float
    give_ask_ratio: float
    is_attack: bool
