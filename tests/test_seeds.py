"""Tests for combinatorial seed planner diversity and prompt specification."""

from fa_tts_dataset.prompts.seeds import SeedPlanner
from fa_tts_dataset.schemas import VALID_CATEGORIES


def test_seed_planner_builds_unique_specs_across_categories() -> None:
    planner = SeedPlanner(base_seed=2026)
    seen_keys: set[str] = set()

    for cat in VALID_CATEGORIES:
        spec0 = planner.build_batch_spec(
            cat,
            0,
            batch_size=25,
            underrepresented_phonemes=["ʒ", "tʃ"],
            overused_openers=["در دنیای امروز"],
        )
        spec1 = planner.build_batch_spec(cat, 1, batch_size=25)
        assert spec0.batch_key != spec1.batch_key
        assert spec0.batch_key not in seen_keys
        seen_keys.add(spec0.batch_key)
        assert sum(spec0.registers.values()) == 25
        assert sum(spec0.tones.values()) == 25
        assert "ʒ tʃ" in spec0.user_prompt
        assert "در دنیای امروز" in spec0.user_prompt
        assert "EXACTLY 25" in spec0.user_prompt
