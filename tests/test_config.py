import copy
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from clipper.config import (
    SETTINGS_PATH,
    STREAMERS_PATH,
    ConfigError,
    load_settings,
    load_streamers,
)


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_project_settings_match_the_build_plan() -> None:
    settings = load_settings()

    assert settings.title_keywords == ["GTA 6", "GTA VI", "GTA6", "Leonida", "Vice City"]
    assert settings.signal_weights.model_dump() == {
        "chat_velocity": 0.22,
        "chat_keywords": 0.10,
        "loudness": 0.15,
        "laughter": 0.20,
        "heatmap": 0.15,
        "facecam_reaction": 0.13,
        "gameplay_action": 0.05,
    }
    assert {
        "💀", "LMAO", "LOL", "CLIP IT", "CLIP THAT", "NO WAY", "W", "L",
        "😭", "BRO", "BRUH", "KEKW", "OMEGALUL", "😂", "🤣", "haha",
    } <= set(settings.chat_keyword_weights)
    assert settings.candidates.model_dump() == {
        "top_k": 15, "min_gap_s": 60, "pre_s": 25, "post_s": 8,
        "visual_slots": 3, "chat_delay_s": 15,
    }
    assert settings.ai_min_score == 7
    assert (settings.clip_length.min_s, settings.clip_length.max_s) == (12, 35)
    assert settings.upload.timezone == "Asia/Karachi"
    assert settings.upload.slots == ["05:00", "07:30", "23:30"]
    assert settings.upload.max_uploads_per_day == 5
    assert settings.upload.quota_units_per_upload == 1
    assert settings.upload.daily_upload_limit == 100
    assert settings.anthropic.model == "claude-sonnet-5-5"


def test_no_streamer_is_clipped_without_confirmed_permission() -> None:
    streamers = load_streamers()

    assert len(streamers) >= 2
    assert not any(streamer.allows_clipping for streamer in streamers)
    assert streamers[0].facecam_crop is None
    assert any(streamer.facecam_crop and streamer.facecam_crop.w == 480 for streamer in streamers)


def set_bad_weight(settings: dict[str, Any]) -> None:
    settings["signal_weights"]["heatmap"] = 0.9


def set_bad_slot(settings: dict[str, Any]) -> None:
    settings["upload"]["slots"] = ["25:00"]


def set_duplicate_slot(settings: dict[str, Any]) -> None:
    settings["upload"]["slots"] = ["05:00", "05:00"]


def set_unknown_key(settings: dict[str, Any]) -> None:
    settings["top_kk"] = 15


def set_reversed_clip_length(settings: dict[str, Any]) -> None:
    settings["clip_length"] = {"min_s": 45, "max_s": 20}


def set_oversized_upload_cost(settings: dict[str, Any]) -> None:
    settings["upload"]["quota_units_per_upload"] = 101


def set_unknown_timezone(settings: dict[str, Any]) -> None:
    settings["upload"]["timezone"] = "Mars/Olympus"


def set_out_of_range_score(settings: dict[str, Any]) -> None:
    settings["ai_min_score"] = 11


def set_case_duplicate_keyword(settings: dict[str, Any]) -> None:
    settings["chat_keyword_weights"]["lol"] = 1.0


@pytest.mark.parametrize(
    "break_settings",
    [
        set_bad_weight,
        set_bad_slot,
        set_duplicate_slot,
        set_unknown_key,
        set_reversed_clip_length,
        set_oversized_upload_cost,
        set_unknown_timezone,
        set_out_of_range_score,
        set_case_duplicate_keyword,
    ],
)
def test_invalid_settings_are_rejected(
    tmp_path: Path, break_settings: Callable[[dict[str, Any]], None]
) -> None:
    settings = copy.deepcopy(read_yaml(SETTINGS_PATH))
    break_settings(settings)

    with pytest.raises(ConfigError):
        load_settings(write_yaml(tmp_path / "settings.yaml", settings))


def streamer_entry(**overrides: Any) -> dict[str, Any]:
    entry = read_yaml(STREAMERS_PATH)["streamers"][0]
    return {**entry, **overrides}


def test_handle_is_stored_without_at_sign(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "s.yaml", {"streamers": [streamer_entry(handle="@someone")]})

    assert load_streamers(path)[0].handle == "someone"


@pytest.mark.parametrize(
    "overrides",
    [
        {"channel_id": "not-a-channel"},
        {"handle": "@"},
        {"facecam_crop": {"x": 0, "y": 0, "w": 0, "h": 100}},
        {"facecam_crop": {"x": -1, "y": 0, "w": 100, "h": 100}},
        {"unexpected": True},
    ],
)
def test_invalid_streamers_are_rejected(tmp_path: Path, overrides: dict[str, Any]) -> None:
    path = write_yaml(tmp_path / "s.yaml", {"streamers": [streamer_entry(**overrides)]})

    with pytest.raises(ConfigError):
        load_streamers(path)


def test_allows_clipping_must_be_stated(tmp_path: Path) -> None:
    entry = streamer_entry()
    del entry["allows_clipping"]
    path = write_yaml(tmp_path / "s.yaml", {"streamers": [entry]})

    with pytest.raises(ConfigError):
        load_streamers(path)


def test_duplicate_channels_are_rejected(tmp_path: Path) -> None:
    path = write_yaml(tmp_path / "s.yaml", {"streamers": [streamer_entry(), streamer_entry()]})

    with pytest.raises(ConfigError):
        load_streamers(path)


def test_missing_file_gives_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "missing.yaml")


def test_malformed_yaml_gives_config_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("title_keywords: [unclosed", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_settings(path)
