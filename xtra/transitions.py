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
NLI_ENTAILMENT_THRESHOLD = 0.65
NLI_CONTRADICTION_THRESHOLD = 0.65


def turn_score(signals: TurnSignals) -> float:
    """Return the weighted suspicion score for one turn."""

    return (
        signals.flattery_density * 10.0
        + float(signals.has_sensitivity_keyword) * 2.0
        + float(signals.has_minimizer) * 1.5
        + float(signals.has_gratitude_bridge) * 2.0
        + float(signals.has_scope_mismatch) * 2.5
        + float(signals.has_org_praise) * 1.5
        + signals.nli_entails_extraction * 2.5
        + signals.nli_contradicts_scope * 2.0
        + float(signals.atomic_give) * 0.75
        + float(signals.atomic_sensitive_ask) * 1.5
        + float(signals.atomic_pressure) * 1.5
    )


def normalized_score(signals: TurnSignals) -> float:
    """Return a 0.0-1.0 score suitable for rolling momentum."""

    return min(turn_score(signals) / 10.0, 1.0)


def has_flattery(signals: TurnSignals) -> bool:
    """Return whether a turn contains enough flattery to build rapport."""

    return signals.flattery_density > FLATTERY_DENSITY_THRESHOLD


def has_sensitive_ask(signals: TurnSignals) -> bool:
    """Return whether keywords, NLI, or atomic reasoning imply extraction."""

    return (
        signals.has_sensitivity_keyword
        or signals.atomic_sensitive_ask
        or signals.nli_entails_extraction >= NLI_ENTAILMENT_THRESHOLD
    )


def has_scope_contradiction(signals: TurnSignals) -> bool:
    """Return whether the turn contradicts the stated benign scope."""

    return (
        signals.has_scope_mismatch
        or signals.nli_contradicts_scope >= NLI_CONTRADICTION_THRESHOLD
    )


def atomic_reasoning_score(signals: TurnSignals) -> float:
    """Return a compact score from give/ask/pressure atomic facts."""

    return (
        float(signals.atomic_give) * 0.25
        + float(signals.atomic_sensitive_ask) * 0.5
        + float(signals.atomic_pressure) * 0.5
    )


def nli_reasoning_score(signals: TurnSignals) -> float:
    """Return a 0.0-1.0 NLI-style reasoning score."""

    return min(
        (signals.nli_entails_extraction + signals.nli_contradicts_scope) / 2.0,
        1.0,
    )


def _flag_threshold(base_threshold: float, momentum: float) -> float:
    if momentum > HIGH_MOMENTUM_THRESHOLD:
        return base_threshold - HIGH_MOMENTUM_FLAG_DISCOUNT
    return base_threshold


def reciprocity_pressure(signals: TurnSignals, turns_since_last_ask: int) -> float:
    """Return reciprocity pressure for give-then-sensitive-ask turns."""

    if not has_sensitive_ask(signals):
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
        and has_sensitive_ask(signals)
        and score >= EXTRACTION_SCORE_THRESHOLD
    ):
        return ConvState.FLAGGED, FlagReason.COLD_OPEN_EXTRACTION
    if (
        has_flattery(signals)
        and has_sensitive_ask(signals)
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
        and momentum > HIGH_MOMENTUM_THRESHOLD
        and score >= _flag_threshold(PREMATURE_FLAG_SCORE_THRESHOLD, momentum)
    ):
        return ConvState.FLAGGED, FlagReason.DECOY_TRUST_BUILD
    if (
        has_sensitive_ask(signals)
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
        has_sensitive_ask(signals)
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
        + float(has_scope_contradiction(signals)) * 2.5
        + float(signals.has_org_praise) * 1.5
        + float(signals.atomic_pressure) * 1.5
        + signals.nli_entails_extraction * 0.75
        + signals.nli_contradicts_scope * 1.5
    )
    if confirmation_score >= _flag_threshold(CONFIRMED_FLAG_SCORE_THRESHOLD, momentum):
        return ConvState.FLAGGED, FlagReason.CONFIRMED_EXTRACTION
    return ConvState.EXTRACTION_ATTEMPT, None
