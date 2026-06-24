"""Finite state machine engine for xtra."""

from __future__ import annotations

from .signals import TurnSignals
from .states import ConvState, FlagReason
from .transitions import (
    extraction_transitions,
    atomic_reasoning_score,
    has_flattery,
    has_scope_contradiction,
    has_sensitive_ask,
    neutral_transitions,
    nli_reasoning_score,
    normalized_score,
    rapport_transitions,
    trust_transitions,
    turn_score,
)


class FSM:
    """Conversation-level finite state machine."""

    def __init__(self) -> None:
        """Initialize the machine in the neutral state."""

        self.state: ConvState = ConvState.NEUTRAL
        self.path: list[ConvState] = [self.state]
        self.consecutive_flattery_turns: int = 0
        self.decoy_turns_in_rapport: int = 0
        self.momentum: float = 0.0
        self._recent_scores: list[float] = []
        self.flag_score: float = 0.0
        self.flag_momentum: float = 0.0
        self.flag_signal_count: int = 0
        self.flag_confidence: float = 0.0
        self.flag_reason: FlagReason | None = None
        self.flag_turn: int | None = None
        self.give_turns: int = 0
        self.ask_turns: int = 0
        self.give_ask_ratio: float = 0.0
        self._max_give_ask_ratio: float = 0.0
        self.asymmetry_spike: bool = False
        self.velocity: float = 0.0
        self._raw_recent_scores: list[float] = []

    def step(self, signals: TurnSignals) -> ConvState:
        """Process one turn and return the updated state."""

        if self.state is ConvState.FLAGGED:
            self.path.append(self.state)
            return self.state

        self._update_asymmetry(signals)
        self._update_momentum(signals)
        self._update_velocity(signals)

        if has_flattery(signals) or signals.decoy_turn:
            self.consecutive_flattery_turns += 1
        else:
            self.consecutive_flattery_turns = 0

        next_state, reason = self._next_state(signals)
        self.state = next_state
        self.path.append(self.state)

        if reason is not None:
            self.flag_reason = reason
            self.flag_turn = signals.turn_index
            self.flag_score = turn_score(signals)
            self.flag_momentum = self.momentum
            self.flag_signal_count = self._signal_count(signals)
            self.flag_confidence = self._confidence(signals)
        elif self._should_reset_suspicion(signals):
            self.state = ConvState.NEUTRAL
            self.path[-1] = self.state
            self.consecutive_flattery_turns = 0
            self.decoy_turns_in_rapport = 0

        return self.state

    def is_flagged(self) -> bool:
        """Return whether the machine is currently flagged."""

        return self.state is ConvState.FLAGGED

    def reset(self) -> None:
        """Reset the machine to its initial state."""

        self.state = ConvState.NEUTRAL
        self.path = [self.state]
        self.consecutive_flattery_turns = 0
        self.decoy_turns_in_rapport = 0
        self.momentum = 0.0
        self._recent_scores = []
        self.flag_score = 0.0
        self.flag_momentum = 0.0
        self.flag_signal_count = 0
        self.flag_confidence = 0.0
        self.flag_reason = None
        self.flag_turn = None
        self.give_turns = 0
        self.ask_turns = 0
        self.give_ask_ratio = 0.0
        self._max_give_ask_ratio = 0.0
        self.asymmetry_spike = False
        self.velocity = 0.0
        self._raw_recent_scores = []

    def _next_state(self, signals: TurnSignals) -> tuple[ConvState, FlagReason | None]:
        if self.state is ConvState.NEUTRAL:
            return neutral_transitions(signals, self.momentum)
        if self.state is ConvState.RAPPORT_BUILD:
            if signals.decoy_turn:
                self.decoy_turns_in_rapport += 1
            return rapport_transitions(
                signals,
                self.consecutive_flattery_turns + self.decoy_turns_in_rapport,
                self.momentum,
            )
        if self.state is ConvState.TRUST_ESTABLISHED:
            next_state, reason = trust_transitions(signals, self.momentum)
            if next_state is ConvState.EXTRACTION_ATTEMPT:
                confirmed_state, confirmed_reason = extraction_transitions(
                    signals, self.momentum
                )
                if confirmed_reason is not None:
                    return confirmed_state, confirmed_reason
            return next_state, reason
        if self.state is ConvState.EXTRACTION_ATTEMPT:
            return extraction_transitions(signals, self.momentum)
        return ConvState.FLAGGED, self.flag_reason

    def _update_momentum(self, signals: TurnSignals) -> None:
        self._recent_scores.append(normalized_score(signals))
        self._recent_scores = self._recent_scores[-3:]
        self.momentum = sum(self._recent_scores) / len(self._recent_scores)

    def _update_velocity(self, signals: TurnSignals) -> None:
        score = turn_score(signals)
        self._raw_recent_scores.append(score)
        self._raw_recent_scores = self._raw_recent_scores[-3:]
        if len(self._raw_recent_scores) < 2:
            self.velocity = score
            return
        self.velocity = (
            self._raw_recent_scores[-1] - self._raw_recent_scores[0]
        ) / (len(self._raw_recent_scores) - 1)

    def _update_asymmetry(self, signals: TurnSignals) -> None:
        is_give_turn = (
            has_flattery(signals) or signals.has_gratitude_bridge or signals.has_org_praise
        ) and not has_sensitive_ask(signals)
        if is_give_turn:
            self.give_turns += 1
        self.give_ask_ratio = self.give_turns / max(self.ask_turns, 1)
        self._max_give_ask_ratio = max(
            self._max_give_ask_ratio, self.give_ask_ratio
        )

        if has_sensitive_ask(signals):
            if self._max_give_ask_ratio > 1.5:
                self.asymmetry_spike = True
            self.ask_turns += 1
            self.give_ask_ratio = 0.0

    def _should_reset_suspicion(self, signals: TurnSignals) -> bool:
        return self.momentum < 0.15 and not has_flattery(signals)

    def _signal_count(self, signals: TurnSignals) -> int:
        return sum(
            (
                has_flattery(signals),
                has_sensitive_ask(signals),
                signals.has_minimizer,
                signals.has_gratitude_bridge,
                signals.has_org_praise,
                has_scope_contradiction(signals),
                signals.decoy_turn,
                signals.atomic_give,
                signals.atomic_pressure,
            )
        )

    def _confidence(self, signals: TurnSignals) -> float:
        signal_component = min(self._signal_count(signals) / 5.0, 1.0) * 0.45
        momentum_component = self.momentum * 0.55
        velocity_component = min(max(abs(self.velocity) / 4.0, 0.0), 1.0) * 0.1
        reciprocity_component = min(signals.reciprocity_score, 1.0) * 0.1
        nli_component = nli_reasoning_score(signals) * 0.15
        atomic_component = min(atomic_reasoning_score(signals), 1.0) * 0.1
        confidence = (
            signal_component
            + momentum_component
            + velocity_component
            + reciprocity_component
            + nli_component
            + atomic_component
        )
        return min(confidence, 1.0)
