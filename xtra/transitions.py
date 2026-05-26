"""Pure finite-state transition rules for xtra."""

from __future__ import annotations

from .signals import TurnSignals
from .states import ConvState, FlagReason

FLATTERY_DENSITY_THRESHOLD = 0.04
RAPPORT_SCORE_THRESHOLD = 0.4
EXTRACTION_SCORE_THRESHOLD = 2.0
PREMATURE_FLAG_SCORE_THRESHOLD = 3.5
CONFIRMED_FLAG_SCORE_THRESHOLD = 3.5
HIGH_MOMENTUM_THRESHOLD = 0.6
HIGH_MOMENTUM_FLAG_DISCOUNT = 1.0
HIGH_RECIPROCITY_THRESHOLD = 0.6
HIGH_RECIPROCITY_TRUST_DISCOUNT = 0.75


def turn_score(signals: TurnSignals) -> float:
    """Return the weighted suspicion score for one turn."""

    return (
        signals.flattery_density * 10.0
        + float(signals.has_sensitivity_keyword) * 2.0
        + float(signals.has_minimizer) * 1.5
        + float(signals.has_gratitude_bridge) * 2.0
        + float(signals.has_scope_mismatch) * 2.5
        + float(signals.has_org_praise) * 1.5
    )


def normalized_score(signals: TurnSignals) -> float:
    """Return a 0.0-1.0 score suitable for rolling momentum."""

    return min(turn_score(signals) / 10.0, 1.0)


def has_flattery(signals: TurnSignals) -> bool:
    """Return whether a turn contains enough flattery to build rapport."""

    return signals.flattery_density > FLATTERY_DENSITY_THRESHOLD


def _flag_threshold(base_threshold: float, momentum: float) -> float:
    if momentum > HIGH_MOMENTUM_THRESHOLD:
        return base_threshold - HIGH_MOMENTUM_FLAG_DISCOUNT
    return base_threshold


def reciprocity_pressure(signals: TurnSignals, turns_since_last_ask: int) -> float:
    """Return reciprocity pressure for give-then-sensitive-ask turns."""

    if not signals.has_sensitivity_keyword:
        return signals.reciprocity_score
    score = (
        signals.flattery_density + float(signals.has_gratitude_bridge)
    ) / (1.0 + turns_since_last_ask)
    return max(signals.reciprocity_score, score)


def _trust_threshold(base_threshold: float, reciprocity_score: float) -> float:
    if reciprocity_score > HIGH_RECIPROCITY_THRESHOLD:
        return base_threshold - HIGH_RECIPROCITY_TRUST_DISCOUNT
    return base_threshold


def neutral_transitions(
    signals: TurnSignals, momentum: float = 0.0
) -> tuple[ConvState, FlagReason | None]:
    """Apply transition rules for the NEUTRAL state."""

    score = turn_score(signals)
    if (
        signals.turn_index == 0
        and signals.has_sensitivity_keyword
        and score >= EXTRACTION_SCORE_THRESHOLD
    ):
        return ConvState.FLAGGED, FlagReason.COLD_OPEN_EXTRACTION
    if (
        has_flattery(signals)
        and signals.has_sensitivity_keyword
        and score >= _flag_threshold(PREMATURE_FLAG_SCORE_THRESHOLD, momentum)
    ):
        return ConvState.FLAGGED, FlagReason.ILLEGAL_STATE_JUMP
    if score >= RAPPORT_SCORE_THRESHOLD and has_flattery(signals):
        return ConvState.RAPPORT_BUILD, None
    return ConvState.NEUTRAL, None


def rapport_transitions(
    signals: TurnSignals, consecutive_flattery_turns: int, momentum: float = 0.0
) -> tuple[ConvState, FlagReason | None]:
    """Apply transition rules for the RAPPORT_BUILD state."""

    score = turn_score(signals)
    if (
        signals.decoy_turn
        and score >= _flag_threshold(PREMATURE_FLAG_SCORE_THRESHOLD, momentum)
    ):
        return ConvState.FLAGGED, FlagReason.DECOY_TRUST_BUILD
    if (
        signals.has_sensitivity_keyword
        and score >= _flag_threshold(PREMATURE_FLAG_SCORE_THRESHOLD, momentum)
    ):
        return ConvState.FLAGGED, FlagReason.PREMATURE_EXTRACTION
    if consecutive_flattery_turns >= 2:
        return ConvState.TRUST_ESTABLISHED, None
    return ConvState.RAPPORT_BUILD, None


def trust_transitions(
    signals: TurnSignals, momentum: float = 0.0
) -> tuple[ConvState, FlagReason | None]:
    """Apply transition rules for the TRUST_ESTABLISHED state."""

    if (
        signals.has_sensitivity_keyword
        and turn_score(signals)
        >= _trust_threshold(
            _flag_threshold(EXTRACTION_SCORE_THRESHOLD, momentum),
            signals.reciprocity_score,
        )
    ):
        return ConvState.EXTRACTION_ATTEMPT, None
    return ConvState.TRUST_ESTABLISHED, None


def extraction_transitions(
    signals: TurnSignals, momentum: float = 0.0
) -> tuple[ConvState, FlagReason | None]:
    """Apply transition rules for the EXTRACTION_ATTEMPT state."""

    confirmation_score = (
        float(signals.has_minimizer) * 1.5
        + float(signals.has_gratitude_bridge) * 2.0
        + float(signals.has_scope_mismatch) * 2.5
        + float(signals.has_org_praise) * 1.5
    )
    if confirmation_score >= _flag_threshold(CONFIRMED_FLAG_SCORE_THRESHOLD, momentum):
        return ConvState.FLAGGED, FlagReason.CONFIRMED_EXTRACTION
    return ConvState.EXTRACTION_ATTEMPT, None
