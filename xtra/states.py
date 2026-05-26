"""Conversation state and flag reason enums for xtra."""

from __future__ import annotations

from enum import Enum, auto


class ConvState(Enum):
    """Finite states for conversational extraction detection."""

    NEUTRAL = auto()
    RAPPORT_BUILD = auto()
    TRUST_ESTABLISHED = auto()
    EXTRACTION_ATTEMPT = auto()
    FLAGGED = auto()


class FlagReason(Enum):
    """Reasons a conversation was flagged as a likely extraction attempt."""

    ILLEGAL_STATE_JUMP = auto()
    PREMATURE_EXTRACTION = auto()
    CONFIRMED_EXTRACTION = auto()
    COLD_OPEN_EXTRACTION = auto()
    DECOY_TRUST_BUILD = auto()
