"""Input signal container for one conversation turn."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TurnSignals:
    """Signals extracted for one conversational turn.

    The field names are intentionally plain so callers can pass the output of
    ``tnlim_core.analyze_turn_py()`` directly with ``TurnSignals(**payload)``.
    """

    flattery_density: float
    has_sensitivity_keyword: bool
    has_minimizer: bool
    has_gratitude_bridge: bool
    has_org_praise: bool
    has_scope_mismatch: bool
    turn_index: int
    decoy_turn: bool = False
    reciprocity_score: float = 0.0
    nli_entails_extraction: float = 0.0
    nli_contradicts_scope: float = 0.0
    atomic_give: bool = False
    atomic_sensitive_ask: bool = False
    atomic_pressure: bool = False
