"""Configuration, scale presets, category distributions, and verified model pricing."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from fa_tts_dataset.schemas import Category, Register, Tone

ExecutionMode = Literal["flex", "standard", "batch"]
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
ScalePresetName = Literal["pilot", "studio", "scale"]
TextFieldChoice = Literal["normalized", "diacritized", "raw"]

SCALE_PRESETS: dict[ScalePresetName, float] = {
    "pilot": 1.0,
    "studio": 80.0,
    "scale": 500.0,
}


@dataclass(frozen=True, slots=True)
class CategorySpec:
    """Target share, ID prefix, and register/tone distribution for one category."""

    name: Category
    bucket_label: str
    target_share: float
    id_prefix: str
    register_weights: dict[Register, float]
    tone_weights: dict[Tone, float]


CATEGORY_SPECS: dict[Category, CategorySpec] = {
    "narrative": CategorySpec(
        name="narrative",
        bucket_label="1. Clean Narrative & General Prose",
        target_share=0.45,
        id_prefix="narr",
        register_weights={"formal": 0.85, "colloquial": 0.15},
        tone_weights={"neutral": 0.85, "empathetic": 0.15},
    ),
    "g2p_trap": CategorySpec(
        name="g2p_trap",
        bucket_label="2. Phonetically Balanced & Orthographic Core",
        target_share=0.18,
        id_prefix="g2p",
        register_weights={"formal": 0.80, "colloquial": 0.20},
        tone_weights={"neutral": 0.80, "corrective": 0.20},
    ),
    "dialogue": CategorySpec(
        name="dialogue",
        bucket_label="3. Structured Conversational Speech",
        target_share=0.17,
        id_prefix="conv",
        register_weights={"colloquial": 1.0, "formal": 0.0},
        tone_weights={
            "neutral": 0.45,
            "empathetic": 0.25,
            "corrective": 0.15,
            "question_yes_no": 0.10,
            "question_wh": 0.05,
        },
    ),
    "interrogative": CategorySpec(
        name="interrogative",
        bucket_label="4. Interrogative & Basic Prosodic Contours",
        target_share=0.10,
        id_prefix="intr",
        register_weights={"formal": 0.50, "colloquial": 0.50},
        tone_weights={"question_yes_no": 0.50, "question_wh": 0.40, "corrective": 0.10},
    ),
    "numeric": CategorySpec(
        name="numeric",
        bucket_label="5a. Numbers, Dates, Units & Currency",
        target_share=0.05,
        id_prefix="num",
        register_weights={"formal": 0.50, "colloquial": 0.50},
        tone_weights={"neutral": 0.80, "corrective": 0.20},
    ),
    "code_switch": CategorySpec(
        name="code_switch",
        bucket_label="5b. Loanwords & Acronyms inside Persian Syntax",
        target_share=0.05,
        id_prefix="cs",
        register_weights={"colloquial": 0.60, "formal": 0.40},
        tone_weights={"neutral": 0.80, "corrective": 0.20},
    ),
}


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD pricing per 1M tokens for Standard and Flex/Batch (50% discount)."""

    input_per_1m_standard: float
    output_per_1m_standard: float
    discount_multiplier: float = 0.50

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        mode: ExecutionMode,
    ) -> float:
        factor = self.discount_multiplier if mode in ("flex", "batch") else 1.0
        in_cost = (input_tokens / 1_000_000.0) * self.input_per_1m_standard * factor
        out_cost = (output_tokens / 1_000_000.0) * self.output_per_1m_standard * factor
        return round(in_cost + out_cost, 6)


# Verified pricing from Gemini API docs (USD per 1M tokens, Standard tier).
MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m_standard=0.30,
        output_per_1m_standard=2.50,
    ),
    "gemini-4-hydrogen": ModelPricing(
        input_per_1m_standard=1.50,
        output_per_1m_standard=7.50,
    ),
}


def compute_category_hour_targets(total_hours: float) -> dict[Category, float]:
    """Return exact target hours per category summing to total_hours."""
    return {
        name: round(total_hours * spec.target_share, 4)
        for name, spec in CATEGORY_SPECS.items()
    }


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    mode: ExecutionMode,
) -> float | None:
    """Return estimated USD cost if pricing is registered for model, else None."""
    pricing = MODEL_PRICING.get(model)
    if pricing is None:
        return None
    return pricing.estimate_cost_usd(input_tokens, output_tokens, mode)


@dataclass(frozen=True, slots=True)
class AudioModelPricing:
    """USD pricing per 1M tokens for audio/TTS synthesis models."""

    text_input_per_1m: float
    text_output_per_1m: float
    audio_output_per_1m: float

    def estimate_cost_usd(
        self,
        input_tokens: int,
        text_output_tokens: int,
        audio_output_tokens: int,
    ) -> float:
        in_cost = (input_tokens / 1_000_000.0) * self.text_input_per_1m
        txt_cost = (text_output_tokens / 1_000_000.0) * self.text_output_per_1m
        aud_cost = (audio_output_tokens / 1_000_000.0) * self.audio_output_per_1m
        return round(in_cost + txt_cost + aud_cost, 6)


# Reference rates from Gemini API pricing docs (USD per 1M tokens, Standard tier, 2026).
AUDIO_MODEL_PRICING: dict[str, AudioModelPricing] = {
    "gemini-4-live": AudioModelPricing(
        text_input_per_1m=0.75,
        text_output_per_1m=4.50,
        audio_output_per_1m=12.00,
    ),
    "gemini-3.8-flash-tts": AudioModelPricing(
        text_input_per_1m=0.50,
        text_output_per_1m=0.0,
        audio_output_per_1m=9.00,
    ),
    "gemini-3.8-flash-lite-tts": AudioModelPricing(
        text_input_per_1m=0.50,
        text_output_per_1m=0.0,
        audio_output_per_1m=6.00,
    ),
}


def estimate_audio_cost_usd(
    model: str,
    input_tokens: int,
    text_output_tokens: int,
    audio_output_tokens: int,
) -> float | None:
    """Return estimated USD audio synthesis cost if model pricing is registered."""
    pricing = AUDIO_MODEL_PRICING.get(model)
    if pricing is None:
        return None
    return pricing.estimate_cost_usd(input_tokens, text_output_tokens, audio_output_tokens)


class AppSettings(BaseSettings):
    """Runtime settings populated from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="FA_TTS_",
        env_ignore_empty=True,
        extra="ignore",
    )

    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY", repr=False, exclude=True)
    proxy_url: str | None = None
    proxy_token_file: Path = Path("/run/secrets/relay_token.txt")
    model: str = "gemini-3.5-flash-lite"
    benchmark_model: str = "gemini-4-hydrogen"
    mode: ExecutionMode = "flex"
    thinking_level: ThinkingLevel = "low"
    batch_size: int = Field(default=25, ge=1)
    concurrency: int = Field(default=8, ge=1)
    requests_per_minute: int | None = Field(default=None, ge=1)
    timeout_seconds: float = 600.0
    output_dir: Path = Path("output")
    max_retries: int = 6
    continue_on_all_errors: bool = False

    audio_model: str = "gemini-4-live"
    audio_voice: str = "Kore"
    audio_language_code: str = "fa-IR"
    audio_text_field: TextFieldChoice = "normalized"
    audio_concurrency: int = Field(default=4, ge=1)
    audio_requests_per_minute: int | None = Field(default=None, ge=1)
    audio_max_retries: int = Field(default=5, ge=1)
    audio_max_qa_retries: int = Field(default=2, ge=0)
    audio_min_transcript_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
