from bench.llm_study import score_names
from bench.product_study import _merge, match_events
from gigaamx.names import NameSuggestion
from gigaamx.summary import interruption_events, interruptions
from gigaamx.types import Turn


def test_interruption_events_and_counts_agree():
    turns = [Turn(0.0, 5.0, "A"), Turn(4.0, 9.0, "B"), Turn(8.5, 12.0, "A")]
    ev = interruption_events(turns)
    assert ev == [(4.0, "B", "A"), (8.5, "A", "B")]
    assert interruptions(turns) == {("B", "A"): 1, ("A", "B"): 1}


def test_match_events_needs_time_and_mapped_speakers():
    ref = [(4.0, "S2", "S1"), (20.0, "S1", "S2")]
    hyp = [(4.6, "x", "y"), (20.0, "y", "x"), (30.0, "x", "y")]
    assert match_events(hyp, ref, {"x": "S2", "y": "S1"}) == 2
    assert match_events(hyp, ref, {"x": "S1", "y": "S2"}) == 0  # кто и кого перепутаны
    assert match_events([(6.0, "x", "y")], ref, {"x": "S2", "y": "S1"}) == 0  # дальше допуска


def test_merge_same_speaker_short_pause():
    merged = _merge([Turn(0, 2, "A"), Turn(3, 5, "A"), Turn(10, 11, "A"), Turn(11.5, 12, "B")])
    assert [(t.start, t.end, t.speaker) for t in merged] == [(0, 5, "A"), (10, 11, "A"), (11.5, 12, "B")]


def test_score_names_maps_through_reference_speaker():
    sug = [NameSuggestion("Спикер 1", "Анна", "q", "Спикер 2", 1.0), NameSuggestion("Спикер 2", "Олег", "q", "x", 2.0)]
    r = score_names(sug, {"Спикер 1": "S2", "Спикер 2": "S1"}, {"S2": ["Анна", "Аня"], "S1": "Борис"})
    assert r == {"suggested": 2, "correct": 1, "labeled": 2}
