import math
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
STREAMERS_PATH = CONFIG_DIR / "streamers.yaml"

CHANNEL_ID_PATTERN = re.compile(r"^UC[\w-]{22}$")
SLOT_PATTERN = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class ConfigError(Exception):
    """A config file is missing, unreadable, or invalid."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FacecamCrop(StrictModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: PositiveInt
    h: PositiveInt


class StreamerConfig(StrictModel):
    name: str = Field(min_length=1)
    channel_id: str
    handle: str = Field(min_length=1)
    allows_clipping: bool
    facecam_crop: FacecamCrop | None = None
    notes: str = ""

    @field_validator("channel_id")
    @classmethod
    def check_channel_id(cls, channel_id: str) -> str:
        if not CHANNEL_ID_PATTERN.fullmatch(channel_id):
            raise ValueError("must be 'UC' followed by 22 letters, digits, '_' or '-'")
        return channel_id

    @field_validator("handle")
    @classmethod
    def strip_at_sign(cls, handle: str) -> str:
        stripped = handle.removeprefix("@")
        if not stripped:
            raise ValueError("must not be empty")
        return stripped


class StreamersFile(StrictModel):
    streamers: list[StreamerConfig]

    @model_validator(mode="after")
    def check_unique_channels(self) -> "StreamersFile":
        channel_ids = [streamer.channel_id for streamer in self.streamers]
        if len(channel_ids) != len(set(channel_ids)):
            raise ValueError("channel_id values must be unique")
        return self


class SignalWeights(StrictModel):
    chat_velocity: float = Field(ge=0)
    chat_keywords: float = Field(ge=0)
    loudness: float = Field(ge=0)
    laughter: float = Field(ge=0)
    heatmap: float = Field(ge=0)
    facecam_reaction: float = Field(ge=0)
    gameplay_action: float = Field(ge=0)

    @model_validator(mode="after")
    def check_sum(self) -> "SignalWeights":
        total = sum(self.model_dump().values())
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"weights must add up to 1.0, got {total}")
        return self


class CandidateSettings(StrictModel):
    top_k: PositiveInt
    min_gap_s: PositiveFloat
    pre_s: float = Field(ge=0)
    post_s: float = Field(ge=0)
    visual_slots: int = Field(ge=0)
    chat_delay_s: int = Field(ge=0)

    @model_validator(mode="after")
    def check_visual_slots(self) -> "CandidateSettings":
        if self.visual_slots >= self.top_k:
            raise ValueError("visual_slots must be less than top_k")
        return self


class ClipLength(StrictModel):
    min_s: PositiveFloat
    max_s: PositiveFloat

    @model_validator(mode="after")
    def check_range(self) -> "ClipLength":
        if self.min_s >= self.max_s:
            raise ValueError("min_s must be less than max_s")
        return self


class UploadSettings(StrictModel):
    timezone: str = Field(min_length=1)
    slots: list[str] = Field(min_length=1)
    max_uploads_per_day: PositiveInt
    quota_units_per_upload: PositiveInt
    daily_upload_limit: PositiveInt

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, name: str) -> str:
        try:
            ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"unknown timezone {name!r}") from error
        return name

    @field_validator("slots")
    @classmethod
    def check_slots(cls, slots: list[str]) -> list[str]:
        for slot in slots:
            if not SLOT_PATTERN.fullmatch(slot):
                raise ValueError(f"slot {slot!r} must use 24-hour HH:MM format")
        if len(slots) != len(set(slots)):
            raise ValueError("slots must be unique")
        return slots

    @model_validator(mode="after")
    def check_quota(self) -> "UploadSettings":
        if self.quota_units_per_upload > self.daily_upload_limit:
            raise ValueError("quota_units_per_upload must not exceed daily_upload_limit")
        return self


class AnthropicSettings(StrictModel):
    model: str = Field(min_length=1)


class TranscriptionSettings(StrictModel):
    model_size: str = Field(min_length=1)


class DownloadSettings(StrictModel):
    cookies_from_browser: str | None = None
    cookies_file: str | None = None


class PostizChannel(StrictModel):
    integration_id: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)


class PostizSettings(StrictModel):
    enabled: bool = False
    base_url: str = Field(min_length=1)
    channels: list[PostizChannel] = Field(default_factory=list)

    @field_validator("base_url")
    @classmethod
    def check_base_url(cls, base_url: str) -> str:
        if not base_url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise ValueError("base_url must use https, or http only for a local server")
        return base_url.rstrip("/")


class Settings(StrictModel):
    title_keywords: list[str] = Field(min_length=1)
    signal_weights: SignalWeights
    chat_keyword_weights: dict[str, PositiveFloat] = Field(min_length=1)
    candidates: CandidateSettings
    ai_min_score: int = Field(ge=1, le=10)
    clip_length: ClipLength
    upload: UploadSettings
    anthropic: AnthropicSettings
    transcription: TranscriptionSettings
    downloads: DownloadSettings
    postiz: PostizSettings
    auto_upload: bool = False
    keep_days: PositiveInt = 7
    cleanup_confirmed: bool = False

    @field_validator("title_keywords")
    @classmethod
    def check_title_keywords(cls, keywords: list[str]) -> list[str]:
        if any(not keyword.strip() for keyword in keywords):
            raise ValueError("keywords must not be blank")
        return keywords

    @field_validator("chat_keyword_weights")
    @classmethod
    def check_chat_keywords(cls, weights: dict[str, float]) -> dict[str, float]:
        normalized = [keyword.strip().casefold() for keyword in weights]
        if not all(normalized):
            raise ValueError("keywords must not be blank")
        if len(normalized) != len(set(normalized)):
            raise ValueError("keywords must be unique ignoring case")
        return weights


def _read_yaml(path: Path) -> Any:
    # Explicit UTF-8: the Windows default encoding corrupts the emoji keywords.
    try:
        with path.open(encoding="utf-8") as config_file:
            return yaml.safe_load(config_file)
    except OSError as error:
        raise ConfigError(f"Cannot read {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    try:
        return Settings.model_validate(_read_yaml(path))
    except ValidationError as error:
        raise ConfigError(f"Invalid settings in {path}: {error}") from error


def load_streamers(path: Path = STREAMERS_PATH) -> list[StreamerConfig]:
    try:
        return StreamersFile.model_validate(_read_yaml(path)).streamers
    except ValidationError as error:
        raise ConfigError(f"Invalid streamers in {path}: {error}") from error
