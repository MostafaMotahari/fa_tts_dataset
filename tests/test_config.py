"""Tests for scale presets, category share targets, and model pricing."""

from fa_tts_dataset.config import (
    CATEGORY_SPECS,
    SCALE_PRESETS,
    compute_category_hour_targets,
    estimate_cost_usd,
)


def test_category_shares_sum_to_one() -> None:
    total = sum(spec.target_share for spec in CATEGORY_SPECS.values())
    assert abs(total - 1.0) < 1e-9


def test_scale_presets_hour_distribution() -> None:
    assert SCALE_PRESETS == {"pilot": 1.0, "studio": 80.0, "scale": 500.0}

    targets_500 = compute_category_hour_targets(500.0)
    assert targets_500 == {
        "narrative": 225.0,
        "g2p_trap": 90.0,
        "dialogue": 85.0,
        "interrogative": 50.0,
        "numeric": 25.0,
        "code_switch": 25.0,
    }
    assert sum(targets_500.values()) == 500.0

    targets_80 = compute_category_hour_targets(80.0)
    assert targets_80 == {
        "narrative": 36.0,
        "g2p_trap": 14.4,
        "dialogue": 13.6,
        "interrogative": 8.0,
        "numeric": 4.0,
        "code_switch": 4.0,
    }
    assert abs(sum(targets_80.values()) - 80.0) < 1e-6


def test_cost_estimation_flex_vs_standard() -> None:
    std = estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000, "standard")
    flex = estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000, "flex")
    batch = estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000, "batch")
    assert std == 2.80
    assert flex == 1.40
    assert batch == 1.40
    assert estimate_cost_usd("unknown-model", 1000, 1000, "flex") is None
