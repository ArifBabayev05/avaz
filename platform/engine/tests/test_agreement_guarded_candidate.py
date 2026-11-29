from __future__ import annotations

from azcall.rover import RoverToken
from scripts.build_agreement_guarded_candidate import _keep_anchor_for_agreed_edit


def _token(text: str) -> RoverToken:
    return RoverToken(text, text)


def test_negation_deletion_keeps_anchor() -> None:
    assert _keep_anchor_for_agreed_edit(
        current=_token("olmayıb"),
        agreed=None,
        position=4,
        anchor_length=10,
        minimum_substitution_character_distance=0,
        protect_negation_deletion=True,
        protect_terminal_substitution=False,
    )


def test_terminal_substitution_keeps_anchor() -> None:
    assert _keep_anchor_for_agreed_edit(
        current=_token("dəqiqləş"),
        agreed=_token("bilərsiniz"),
        position=9,
        anchor_length=10,
        minimum_substitution_character_distance=0,
        protect_negation_deletion=False,
        protect_terminal_substitution=True,
    )


def test_non_terminal_non_negation_edit_remains_available() -> None:
    assert not _keep_anchor_for_agreed_edit(
        current=_token("olar"),
        agreed=None,
        position=4,
        anchor_length=10,
        minimum_substitution_character_distance=2,
        protect_negation_deletion=True,
        protect_terminal_substitution=True,
    )
