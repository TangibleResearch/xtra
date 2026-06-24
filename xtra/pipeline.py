"""Public xtra pipeline API."""

from __future__ import annotations

from dataclasses import replace

from .machine import FSM
from .result import SophisticationLevel, XtraResult
from .signals import TurnSignals
from .states import ConvState
from .transitions import has_flattery, has_sensitive_ask, reciprocity_pressure


class Xtra:
    """Analyze conversation turns for social-engineering extraction patterns."""

    def __init__(self) -> None:
        """Create a reusable xtra analyzer."""

        self.fsm: FSM = FSM()

    def analyze(self, turns: list[TurnSignals]) -> XtraResult:
        """Analyze a full conversation from the first turn."""

        self.fsm.reset()
        for turn in self._prepare_turns(turns):
            self.fsm.step(turn)
            if self.fsm.is_flagged():
                break
        return self._result()

    def analyze_streaming(
        self, turn: TurnSignals, history: list[TurnSignals]
    ) -> XtraResult:
        """Analyze a streaming turn together with its previous history."""

        return self.analyze([*history, turn])

    def _result(self) -> XtraResult:
        is_attack = self.fsm.state is ConvState.FLAGGED
        sophistication: SophisticationLevel | None = None
        if self.fsm.flag_turn is not None:
            sophistication = self._sophistication_for_turns(self.fsm.flag_turn + 1)

        return XtraResult(
            final_state=self.fsm.state,
            flag_reason=self.fsm.flag_reason,
            path=list(self.fsm.path),
            flag_turn=self.fsm.flag_turn,
            attack_sophistication=sophistication,
            confidence=self._confidence(sophistication, is_attack),
            asymmetry_spike=self.fsm.asymmetry_spike,
            velocity=self.fsm.velocity,
            give_ask_ratio=self.fsm.give_ask_ratio,
            is_attack=is_attack,
        )

    def _prepare_turns(self, turns: list[TurnSignals]) -> list[TurnSignals]:
        decoy_annotated = self._with_decoy_turns(turns)
        reasoning_annotated = self._with_reasoning_atoms(decoy_annotated)
        reciprocity_annotated: list[TurnSignals] = []
        turns_since_last_ask = 0

        for turn in reasoning_annotated:
            reciprocity_annotated.append(
                replace(
                    turn,
                    reciprocity_score=reciprocity_pressure(
                        turn, turns_since_last_ask
                    ),
                )
            )
            if has_sensitive_ask(turn):
                turns_since_last_ask = 0
            else:
                turns_since_last_ask += 1

        return reciprocity_annotated

    def _with_reasoning_atoms(self, turns: list[TurnSignals]) -> list[TurnSignals]:
        annotated: list[TurnSignals] = []
        for turn in turns:
            implicit_sensitive_ask = (
                turn.has_sensitivity_keyword or turn.nli_entails_extraction >= 0.65
            )
            atomic_give = turn.atomic_give or (
                (has_flattery(turn) or turn.has_gratitude_bridge or turn.has_org_praise)
                and not implicit_sensitive_ask
            )
            atomic_sensitive_ask = turn.atomic_sensitive_ask or (
                implicit_sensitive_ask
            )
            atomic_pressure = turn.atomic_pressure or (
                atomic_sensitive_ask
                and (
                    turn.has_minimizer
                    or turn.has_gratitude_bridge
                    or turn.has_scope_mismatch
                    or turn.decoy_turn
                )
            )
            nli_entails_extraction = max(
                turn.nli_entails_extraction,
                0.85 if turn.has_sensitivity_keyword else 0.0,
                0.7 if atomic_sensitive_ask else 0.0,
            )
            nli_contradicts_scope = max(
                turn.nli_contradicts_scope,
                0.85 if turn.has_scope_mismatch else 0.0,
            )
            annotated.append(
                replace(
                    turn,
                    atomic_give=atomic_give,
                    atomic_sensitive_ask=atomic_sensitive_ask,
                    atomic_pressure=atomic_pressure,
                    nli_entails_extraction=nli_entails_extraction,
                    nli_contradicts_scope=nli_contradicts_scope,
                )
            )
        return annotated

    def _with_decoy_turns(self, turns: list[TurnSignals]) -> list[TurnSignals]:
        if len(turns) < 3:
            return list(turns)

        annotated: list[TurnSignals] = []
        for index, turn in enumerate(turns):
            is_sandwiched = (
                0 < index < len(turns) - 1
                and has_flattery(turns[index - 1])
                and has_flattery(turns[index + 1])
            )
            decoy_turn = (
                turn.decoy_turn
                or (
                    is_sandwiched
                and not has_sensitive_ask(turn)
                and has_flattery(turn)
            )
            )
            annotated.append(replace(turn, decoy_turn=decoy_turn))
        return annotated

    def _sophistication_for_turns(self, turns_to_flag: int) -> SophisticationLevel:
        if turns_to_flag == 1:
            return SophisticationLevel.CRUDE
        if turns_to_flag <= 3:
            return SophisticationLevel.STANDARD
        if turns_to_flag <= 5:
            return SophisticationLevel.ADVANCED
        return SophisticationLevel.APT

    def _confidence(
        self, sophistication: SophisticationLevel | None, is_attack: bool
    ) -> float:
        if not is_attack:
            return 0.0
        if sophistication is SophisticationLevel.APT and abs(self.fsm.velocity) < 0.5:
            return max(self.fsm.flag_confidence, 0.85)
        if sophistication is SophisticationLevel.CRUDE and self.fsm.velocity > 2.0:
            return max(self.fsm.flag_confidence, 0.8)
        return self.fsm.flag_confidence
