import math

import numpy as np
import pytest

from gigaamx.config import CleanupConfig
from gigaamx.postprocess import (
    SpeakerProfile,
    apply_phantom_merges,
    clean_turns,
    drop_micro_turns,
    merge_gaps,
    merge_per_speaker,
    overlap_ratio,
    overlap_regions,
    plan_phantom_merges,
    profile_speakers,
    smooth_flips,
)
from gigaamx.types import Turn as T


def vec(cos_to_axis0: float, axis: int, dim: int = 6) -> np.ndarray:
    """Единичный вектор с заданным косинусом к оси 0, остаток — по оси axis."""
    v = np.zeros(dim)
    v[0] = cos_to_axis0
    v[axis] = math.sqrt(1 - cos_to_axis0**2)
    return v


def prof(label, duration, share, centroid, n_emb=50, max_turn=10.0):
    return SpeakerProfile(label, duration, share, n_turns=10, max_turn=max_turn, n_embeddings=n_emb, centroid=centroid)


def recording_like_profiles():
    """Как на эталонной записи: фантом D похож на A (0,68), тихий живой C — меньше (0,57)."""
    return {
        "A": prof("A", 721, 0.567, vec(1.0, 1)),
        "B": prof("B", 433, 0.340, vec(0.0, 2)),
        "C": prof("C", 69, 0.054, vec(0.57, 3)),
        "D": prof("D", 48, 0.038, vec(0.68, 4)),
    }


# ---------- фантомы ----------


def test_phantom_merged_into_most_similar_voice():
    plans = plan_phantom_merges(recording_like_profiles(), CleanupConfig())
    assert [(p.source, p.method, p.target) for p in plans] == [("D", "голос", "A")]
    assert plans[0].similarity == pytest.approx(0.68, abs=1e-3)


def test_quiet_real_speaker_is_kept():
    plans = plan_phantom_merges(recording_like_profiles(), CleanupConfig())
    assert "C" not in {p.source for p in plans}


def test_min_speakers_is_respected():
    assert plan_phantom_merges(recording_like_profiles(), CleanupConfig(), min_speakers=4) == []


def test_disabled_cleanup_merges_nothing():
    assert plan_phantom_merges(recording_like_profiles(), CleanupConfig(phantoms=False)) == []


def test_small_phantom_can_merge_into_validated_quiet_speaker():
    profiles = recording_like_profiles()
    c = profiles["C"].centroid
    e = 0.8 * c + 0.6 * vec(0.0, 5)  # косинус с C = 0,8
    profiles["E"] = prof("E", 10, 0.008, e)
    plans = {p.source: p.target for p in plan_phantom_merges(profiles, CleanupConfig())}
    assert plans == {"D": "A", "E": "C"}


def test_unreliable_embedding_goes_to_context():
    profiles = recording_like_profiles()
    profiles["D"].n_embeddings = 1
    plans = plan_phantom_merges(profiles, CleanupConfig())
    assert [(p.source, p.method, p.target) for p in plans] == [("D", "контекст", None)]


def test_ultra_short_only_speaker_is_candidate_even_with_big_share():
    profiles = {
        "A": prof("A", 100, 0.6, vec(1.0, 1)),
        "B": prof("B", 50, 0.3, vec(0.0, 2)),
        "U": prof("U", 17, 0.1, vec(0.9, 3), max_turn=0.6),  # только «угу» по полсекунды
    }
    plans = plan_phantom_merges(profiles, CleanupConfig(phantom_max_share=0.05))
    assert [(p.source, p.target) for p in plans] == [("U", "A")]


def test_all_small_speakers_use_largest_as_anchor():
    profiles = {f"S{i}": prof(f"S{i}", 10 + i, 0.08, vec(0.0, 1 + i % 5)) for i in range(5)}
    plans = plan_phantom_merges(profiles, CleanupConfig())
    assert "S4" not in {p.source for p in plans}  # самый крупный — опора


# ---------- контекстное слияние: фантомные «угу» ----------


def test_context_backchannel_goes_to_listener_not_to_current_talker():
    regular = [T(0, 30, "A"), T(15.0, 15.4, "P"), T(30, 60, "B"), T(45.0, 45.3, "P"), T(60, 90, "A")]
    exclusive = [
        T(0, 15, "A"),
        T(15.0, 15.4, "P"),
        T(15.4, 30, "A"),
        T(30, 45, "B"),
        T(45.0, 45.3, "P"),
        T(45.3, 60, "B"),
        T(60, 90, "A"),
    ]
    profiles = profile_speakers(regular, {}, {})
    plans = plan_phantom_merges(profiles, CleanupConfig())
    assert [(p.source, p.method) for p in plans] == [("P", "контекст")]
    excl, reg, merges = apply_phantom_merges(exclusive, regular, plans, profiles, window=3.0)
    owner = {round(t.start, 1): t.speaker for t in excl}
    assert owner[15.0] == "B"  # «угу» поверх A сказал не A
    assert owner[45.0] == "A"
    assert "P" not in {t.speaker for t in reg}
    assert merges[0].method == "контекст"


def test_context_fragment_goes_to_surrounding_speaker():
    regular = [T(0, 10, "A"), T(10.0, 10.5, "P"), T(10.5, 20, "A"), T(20, 30, "B")]
    profiles = profile_speakers(regular, {}, {})
    plans = plan_phantom_merges(profiles, CleanupConfig())
    excl, _, merges = apply_phantom_merges(list(regular), regular, plans, profiles, window=3.0)
    assert excl == [T(0, 20, "A"), T(20, 30, "B")]
    assert (merges[0].source, merges[0].target) == ("P", "A")


def test_voice_merge_relabels_and_joins_turns():
    regular = [T(0, 5, "A"), T(5, 6, "D"), T(6, 10, "A"), T(10, 20, "B")]
    profiles = {
        "A": prof("A", 9, 0.45, vec(1, 1)),
        "B": prof("B", 10, 0.5, vec(0, 2)),
        "D": prof("D", 1, 0.05, vec(0.9, 3)),
    }
    plans = plan_phantom_merges(profiles, CleanupConfig())
    excl, _, merges = apply_phantom_merges(list(regular), regular, plans, profiles, window=3.0)
    assert excl == [T(0, 10, "A"), T(10, 20, "B")]
    assert merges[0].target == "A"
    assert merges[0].share == pytest.approx(0.05)


# ---------- склейка и перескоки ----------


def test_merge_gaps_joins_short_pause_only():
    assert merge_gaps([T(0, 1, "A"), T(1.3, 2, "A")], 0.5) == [T(0, 2, "A")]
    assert merge_gaps([T(0, 1, "A"), T(1.6, 2, "A")], 0.5) == [T(0, 1, "A"), T(1.6, 2, "A")]
    assert merge_gaps([T(0, 1, "A"), T(1.1, 2, "B")], 0.5) == [T(0, 1, "A"), T(1.1, 2, "B")]


def test_merge_per_speaker_handles_overlaps():
    turns = [T(0, 5, "A"), T(4, 6, "B"), T(5.2, 8, "A")]
    assert merge_per_speaker(turns, 0.5) == [T(0, 8, "A"), T(4, 6, "B")]


def test_flip_shorter_than_threshold_is_smoothed():
    turns, n = smooth_flips([T(0, 5, "A"), T(5, 5.2, "B"), T(5.2, 10, "A")], flip_max=0.25, max_gap=0.5)
    assert (turns, n) == ([T(0, 10, "A")], 1)


def test_real_short_reply_is_not_smoothed():
    turns = [T(0, 5, "A"), T(5, 5.8, "B"), T(5.8, 10, "A")]
    assert smooth_flips(turns, 0.25, 0.5) == (turns, 0)


def test_short_turn_separated_by_silence_is_not_a_flip():
    turns = [T(0, 5, "A"), T(6.0, 6.2, "B"), T(7, 10, "A")]
    assert smooth_flips(turns, 0.25, 0.5) == (turns, 0)


def test_micro_turns_removed_then_joined():
    turns, micro, flips = clean_turns([T(0, 5, "A"), T(5, 5.05, "B"), T(5.05, 10, "A")], CleanupConfig())
    assert (turns, micro, flips) == ([T(0, 10, "A")], 1, 0)
    assert drop_micro_turns([T(0, 0.05, "A")], 0.1) == ([], 1)


# ---------- наложения ----------


def test_overlap_regions_and_ratio():
    turns = [T(0, 10, "A"), T(8, 12, "B")]
    assert overlap_regions(turns) == [(8, 10)]
    assert overlap_ratio(turns) == pytest.approx(2 / 12)


def test_touching_turns_do_not_overlap():
    assert overlap_regions([T(0, 5, "A"), T(5, 10, "B")]) == []


def test_three_way_overlap_is_one_region():
    assert overlap_regions([T(0, 10, "A"), T(2, 6, "B"), T(4, 8, "C")]) == [(2, 8)]


def test_profile_shares_sum_to_one():
    p = profile_speakers([T(0, 3, "A"), T(3, 4, "B"), T(4, 8, "A")], {}, {})
    assert p["A"].duration == 7
    assert p["A"].max_turn == 4
    assert sum(x.share for x in p.values()) == pytest.approx(1.0)


def test_short_answers_speaker_with_big_share_is_not_a_phantom():
    # звонок: собеседник отвечает «да/нет» по полсекунды, но это четверть всей речи
    profiles = {
        "A": prof("A", 300, 0.7, vec(1.0, 1)),
        "B": prof("B", 130, 0.3, vec(0.7, 2), max_turn=0.9),
    }
    assert plan_phantom_merges(profiles, CleanupConfig()) == []
