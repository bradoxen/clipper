import json
import shutil
import subprocess
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.engine import Engine
from sqlmodel import Session

from clipper import downloader
from clipper.config import load_settings
from clipper.db import Stream, Streamer, get_engine, init_db
from clipper.signals import audio, chat, common, heatmap, laughter, store, visual
from clipper.signals.chat import ChatMessage
from clipper.signals.visual import Box

CHAT_FIXTURE = Path(__file__).parent / "fixtures" / "live_chat_sample.json"
LENGTH = 1200


def write_wav(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(common.SAMPLE_RATE)
        wav_file.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def assert_valid_signal(values: np.ndarray, length: int = LENGTH) -> None:
    assert values.shape == (length,)
    assert values.dtype == np.float32
    assert values.min() >= 0
    assert values.max() <= 1


class TestCommon:
    def test_normalize_treats_99th_percentile_as_full_strength(self) -> None:
        values = np.arange(1000, dtype=float)
        normalized = common.normalize_signal(values)

        assert_valid_signal(normalized, 1000)
        assert normalized[-1] == 1
        assert normalized[500] == pytest.approx(500 / np.percentile(values, 99), abs=1e-4)

    def test_rare_spikes_survive_normalization(self) -> None:
        values = np.zeros(1000)
        values[10] = 4

        assert common.normalize_signal(values)[10] == 1

    def test_scale_floor_keeps_weak_signals_weak(self) -> None:
        assert common.normalize_signal(np.full(100, 0.01), scale_floor=0.1).max() == pytest.approx(0.1)

    def test_bad_numbers_become_zero(self) -> None:
        normalized = common.normalize_signal(np.array([np.nan, np.inf, -5.0, 2.0]))

        assert normalized.tolist()[:3] == [0, 0, 0]

    def test_zscore_finds_a_spike_above_its_baseline(self) -> None:
        values = np.random.default_rng(1).normal(10, 1, LENGTH)
        values[600] = 40
        signal = common.zscore_signal(values, 300)

        assert_valid_signal(signal)
        assert int(np.argmax(signal)) == 600

    def test_flat_signal_has_no_spikes(self) -> None:
        assert common.zscore_signal(np.full(LENGTH, 5.0), 300).max() == 0

    def test_zscore_is_relative_to_the_local_pace(self) -> None:
        values = np.concatenate([np.full(600, 1.0), np.full(600, 100.0)])
        values[300] = 8
        values[900] = 107

        signal = common.zscore_signal(values, 120)

        assert signal[300] > 0.5
        assert signal[900] > 0.5

    def test_fit_length_pads_and_trims(self) -> None:
        assert common.fit_length(np.ones(3), 5).tolist() == [1, 1, 1, 0, 0]
        assert common.fit_length(np.ones(5), 2).tolist() == [1, 1]

    def test_signal_length_rounds_up(self) -> None:
        assert common.signal_length(10.2) == 11

    def test_wrong_audio_format_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "wrong.wav"
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(44100)
            wav_file.writeframes(b"\0" * 400)

        with pytest.raises(ValueError):
            common.load_wav(path)

    def test_corrupt_model_download_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeResponse:
            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                return b"tampered"

        monkeypatch.setattr(common, "MODELS_DIR", tmp_path)
        monkeypatch.setattr(common, "urlopen", lambda *_args, **_kwargs: FakeResponse())

        with pytest.raises(RuntimeError, match="integrity"):
            common.ensure_model("yamnet.tflite")
        assert not (tmp_path / "yamnet.tflite").exists()


class TestChat:
    def test_parser_keeps_only_plain_messages(self) -> None:
        messages = chat.parse_chat(CHAT_FIXTURE)

        assert [message.time_s for message in messages] == [2.5, 4.0, 9.0]
        assert messages[0].text == "NO WAY 😂"
        assert messages[1].text == "nice :face-purple-crying:"

    def test_messages_in_range_includes_start_and_excludes_end(self) -> None:
        texts = [m.text for m in chat.messages_in_range(CHAT_FIXTURE, 4.0, 9.0)]

        assert texts == ["nice :face-purple-crying:"]

    def test_velocity_peaks_at_a_message_burst(self) -> None:
        rng = np.random.default_rng(2)
        messages = [ChatMessage(float(t), "x") for t in rng.integers(0, LENGTH, 1200)]
        messages += [ChatMessage(600.0 + i / 40, "x") for i in range(200)]
        signal = chat.chat_velocity(messages, LENGTH)

        assert_valid_signal(signal)
        assert 595 <= int(np.argmax(signal)) <= 610

    def test_keywords_use_weights_and_whole_words(self) -> None:
        messages = [
            ChatMessage(100.0, "no way"),
            ChatMessage(500.0, "BROWN nowayyy"),
            ChatMessage(900.0, "😂"),
        ]
        signal = chat.chat_keywords(messages, {"NO WAY": 2.0, "BRO": 1.0, "😂": 1.0}, LENGTH)

        assert_valid_signal(signal)
        assert signal[100] > signal[900] > 0
        assert signal[500] == 0

    def test_repeating_a_keyword_in_one_message_counts_once(self) -> None:
        once = chat.chat_keywords([ChatMessage(50.0, "lol")], {"lol": 1.0, "w": 9.0, "x": 9.0}, 100)
        many = chat.chat_keywords([ChatMessage(50.0, "lol lol lol")], {"lol": 1.0, "w": 9.0, "x": 9.0}, 100)

        assert once.tolist() == many.tolist()

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("gggggg", "gg"), ("kyaaaaa", "kyaa"), ("hahahahaha", "hahaha"), ("good", "good")],
    )
    def test_stretched_words_are_shortened(self, text: str, expected: str) -> None:
        assert chat.normalize_stretched_text(text) == expected


class TestHeatmap:
    def test_segments_expand_to_seconds(self) -> None:
        segments = [
            {"start_time": 0.0, "end_time": 2.5, "value": 0.5},
            {"start_time": 2.5, "end_time": 5.0, "value": 1.0},
        ]
        signal = heatmap.expand_heatmap(segments, 6)

        assert_valid_signal(signal, 6)
        assert signal.tolist() == pytest.approx([0.5, 0.5, 1, 1, 1, 0], abs=0.02)

    def test_segments_past_the_end_are_clipped(self) -> None:
        signal = heatmap.expand_heatmap([{"start_time": 3, "end_time": 99, "value": 1}], 5)

        assert signal.tolist() == [0, 0, 0, 1, 1]

    def test_missing_heatmap_is_all_zeros(self) -> None:
        signal = heatmap.heatmap_signal(None, LENGTH)

        assert_valid_signal(signal)
        assert signal.max() == 0


class TestAudio:
    def test_loud_moment_is_found(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(3)
        samples = rng.normal(0, 0.01, 600 * common.SAMPLE_RATE).astype(np.float32)
        samples[300 * common.SAMPLE_RATE:301 * common.SAMPLE_RATE] *= 40
        signal = audio.loudness(write_wav(tmp_path / "a.wav", samples), 600)

        assert_valid_signal(signal, 600)
        assert int(np.argmax(signal)) == 300

    def test_short_audio_is_padded_without_a_false_spike(self) -> None:
        samples = np.random.default_rng(4).normal(0, 0.05, 100 * common.SAMPLE_RATE).astype(np.float32)
        signal = audio.loudness_from_samples(samples, 150)

        assert_valid_signal(signal, 150)
        assert signal[110:].max() == 0


class TestLaughter:
    def test_laughter_and_screams_combine_by_maximum(self) -> None:
        windows = [
            (1000.0, {"Laughter": 0.2, "Yell": 0.6, "Music": 0.1}),
            (1975.0, {"Giggle": 0.3, "Music": 0.9}),
            (5000.0, {"Belly laugh": 0.6}),
            (99_000.0, {"Laughter": 1.0}),
        ]
        scores = laughter.scores_from_windows(windows, 10)

        assert_valid_signal(scores["laughter"], 10)
        assert scores["laughter"][1] == scores["laughter"][5]
        assert scores["laughter"][1] > 0.9

    def test_music_keeps_its_real_confidence(self) -> None:
        scores = laughter.scores_from_windows([(0.0, {"Music": 0.3})], 5)

        assert scores["music"][0] == pytest.approx(0.3)

    def test_quiet_streams_do_not_get_stretched_to_full_laughter(self) -> None:
        scores = laughter.scores_from_windows([(0.0, {"Laughter": 0.01})], 5)

        assert scores["laughter"].max() == pytest.approx(0.1)

    @pytest.mark.skipif(
        not (common.MODELS_DIR / "yamnet.tflite").is_file(), reason="YAMNet is not downloaded"
    )
    def test_real_model_scores_silence_as_no_reaction(self, tmp_path: Path) -> None:
        path = write_wav(tmp_path / "silence.wav", np.zeros(10 * common.SAMPLE_RATE, dtype=np.float32))
        scores = laughter.laughter_and_music(path, 10)

        assert_valid_signal(scores["laughter"], 10)
        assert scores["laughter"].max() < 0.5


class TestVisual:
    def test_facecam_is_the_face_that_stays_in_place(self) -> None:
        rng = np.random.default_rng(5)
        frames = []
        for index in range(40):
            boxes = [Box(20 + index % 5, 240 + index % 4, 80, 80)]
            boxes.append(Box(int(rng.integers(100, 500)), int(rng.integers(0, 200)), 60, 60))
            frames.append(boxes)

        box = visual.locate_facecam(frames)

        assert box is not None
        assert box.x <= 20 and box.y <= 240
        assert box.x + box.w >= 104 and box.y + box.h >= 323
        assert box.x + box.w <= visual.FRAME_WIDTH and box.y + box.h <= visual.FRAME_HEIGHT

    def test_wandering_faces_are_not_a_facecam(self) -> None:
        frames = [[Box(i * 14 % 560, i * 37 % 280, 50, 50)] for i in range(40)]

        assert visual.locate_facecam(frames) is None

    def test_too_few_samples_give_no_facecam(self) -> None:
        assert visual.locate_facecam([[Box(0, 0, 50, 50)]] * 3) is None

    def test_configured_crop_scales_from_1080p(self) -> None:
        assert visual.scale_source_crop({"x": 0, "y": 0, "w": 480, "h": 270}) == Box(0, 0, 160, 90)

    def test_gameplay_mask_hides_the_camera_and_chat_below_it(self) -> None:
        mask = visual.gameplay_mask(Box(500, 0, 140, 100))

        assert not mask[50, 550]
        assert not mask[200, 550]
        assert mask[300, 550]
        assert mask[50, 100]

    def test_expression_score_rises_with_a_big_reaction(self) -> None:
        calm = visual.expression_score({"jawOpen": 0.1})
        shocked = visual.expression_score({"jawOpen": 0.9, "eyeWideLeft": 0.8, "eyeWideRight": 0.8})

        assert shocked > calm

    def test_missing_face_values_are_filled(self) -> None:
        assert visual.fill_missing(np.array([np.nan, 1.0, np.nan, 3.0])).tolist() == [1, 1, 2, 3]
        assert visual.fill_missing(np.full(3, np.nan)).tolist() == [0, 0, 0]

    def test_reaction_and_game_spikes_are_found_separately(self) -> None:
        rng = np.random.default_rng(6)
        expression = rng.normal(0.2, 0.02, LENGTH)
        expression[400:403] = 0.9
        head = rng.normal(0.02, 0.005, LENGTH)
        camera = rng.normal(2, 0.2, LENGTH)
        game = rng.normal(5, 0.5, LENGTH)
        game[800:803] = 40

        signals = visual.combine_visual_features(expression, head, camera, game)

        assert 398 <= int(np.argmax(signals["facecam_reaction"])) <= 404
        assert 798 <= int(np.argmax(signals["gameplay_action"])) <= 804

    def test_one_second_scene_switch_is_not_game_action(self) -> None:
        rng = np.random.default_rng(7)
        quiet = np.zeros(LENGTH)
        game = rng.normal(5, 0.5, LENGTH)
        game[300] = 60
        game[800:806] = 40

        signal = visual.combine_visual_features(quiet, quiet, quiet, game)["gameplay_action"]

        assert signal[298:303].max() == 0
        assert signal[800:806].max() > 0.5

    def test_motion_around_a_scene_cut_is_replaced(self) -> None:
        motion = np.full(20, 5.0)
        motion[9:12] = 80
        cuts = np.zeros(20, dtype=bool)
        cuts[10] = True

        assert visual.remove_scene_cuts(motion, cuts).tolist() == [5.0] * 20

    def test_missing_video_gives_empty_signals(self, tmp_path: Path) -> None:
        signals = visual.visual_signals(tmp_path / "missing.mp4", 20, None)

        assert signals["facecam_reaction"].max() == 0
        assert signals["gameplay_action"].shape == (20,)

    @pytest.mark.skipif(
        shutil.which("ffmpeg") is None
        or not (common.MODELS_DIR / "face_landmarker.task").is_file()
        or not (common.MODELS_DIR / "blaze_face_short_range.tflite").is_file(),
        reason="ffmpeg or face models are not available",
    )
    def test_real_video_with_a_scene_change(self, tmp_path: Path) -> None:
        path = tmp_path / "video.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
             "color=c=black:s=320x180:r=5:d=20", "-f", "lavfi", "-i",
             "color=c=white:s=320x180:r=5:d=20", "-filter_complex",
             "[0][1]overlay=enable='between(t,10,20)'", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
            check=True,
        )
        signals = visual.visual_signals(path, 20, None)

        assert signals["facecam_reaction"].max() == 0
        assert signals["gameplay_action"].max() == 0


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


class TestStore:
    @pytest.fixture
    def stream(
        self, engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[tuple[Stream, Session, dict[str, int]]]:
        monkeypatch.setattr(downloader, "VODS_DIR", tmp_path / "vods")
        directory = tmp_path / "vods" / "abc12345678"
        wav_path = write_wav(directory / "audio.wav", np.zeros(common.SAMPLE_RATE * 5, dtype=np.float32))
        calls = {"loudness": 0, "laughter": 0, "visual": 0, "keywords": 0}

        def fake_loudness(_path: Path, length: int) -> np.ndarray:
            calls["loudness"] += 1
            return np.full(length, 0.5, dtype=np.float32)

        def fake_laughter(_path: Path, length: int) -> dict[str, np.ndarray]:
            calls["laughter"] += 1
            return {"laughter": np.zeros(length), "music": np.zeros(length)}

        def fake_visual(_path: Path, length: int, _crop: object) -> dict[str, np.ndarray]:
            calls["visual"] += 1
            return {"facecam_reaction": np.zeros(length), "gameplay_action": np.zeros(length)}

        real_keywords = chat.chat_keywords

        def counting_keywords(*args: object) -> np.ndarray:
            calls["keywords"] += 1
            return real_keywords(*args)

        monkeypatch.setattr(audio, "loudness", fake_loudness)
        monkeypatch.setattr(laughter, "laughter_and_music", fake_laughter)
        monkeypatch.setattr(visual, "visual_signals", fake_visual)
        monkeypatch.setattr(chat, "chat_keywords", counting_keywords)
        with Session(engine) as session:
            row = Stream(video_id="abc12345678", title="t", duration_s=5.0, wav_path=str(wav_path))
            session.add(row)
            session.commit()
            session.refresh(row)
            yield row, session, calls

    def test_every_signal_is_saved_with_the_stream_length(self, stream: tuple) -> None:
        row, session, _ = stream
        signals = store.extract_signals(row, session, load_settings())

        assert set(signals) == {
            "chat_velocity", "chat_keywords", "loudness", "laughter", "music",
            "heatmap", "facecam_reaction", "gameplay_action",
        }
        assert all(values.shape == (5,) for values in signals.values())
        assert row.status == "signals_done"
        assert Path(row.signals_path).name == "signals.npz"

    def test_second_run_uses_saved_results(self, stream: tuple) -> None:
        row, session, calls = stream
        store.extract_signals(row, session, load_settings())
        store.extract_signals(row, session, load_settings())

        assert calls["loudness"] == calls["laughter"] == calls["visual"] == 1

    def test_force_recalculates(self, stream: tuple) -> None:
        row, session, calls = stream
        store.extract_signals(row, session, load_settings())
        store.extract_signals(row, session, load_settings(), force=True)

        assert calls["loudness"] == 2

    def test_changed_keywords_only_redo_the_keyword_signal(self, stream: tuple) -> None:
        row, session, calls = stream
        settings = load_settings()
        store.extract_signals(row, session, settings)
        settings.chat_keyword_weights["newword"] = 1.0
        store.extract_signals(row, session, settings)

        assert calls["keywords"] == 2
        assert calls["laughter"] == 1

    def test_damaged_cache_is_rebuilt(self, stream: tuple) -> None:
        row, session, calls = stream
        store.extract_signals(row, session, load_settings())
        Path(row.signals_path).write_bytes(b"damaged")

        store.extract_signals(row, session, load_settings())

        assert calls["loudness"] == 2

    def test_failure_is_recorded_on_the_stream(
        self, stream: tuple, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row, session, _ = stream

        def broken(_path: Path, _length: int) -> np.ndarray:
            raise RuntimeError("model failed")

        monkeypatch.setattr(audio, "loudness", broken)

        with pytest.raises(RuntimeError):
            store.extract_signals(row, session, load_settings())
        assert row.status == "failed"
        assert "model failed" in row.error

    def test_stream_without_audio_is_refused(self, engine: Engine) -> None:
        with Session(engine) as session:
            row = Stream(video_id="abc12345678", title="t", duration_s=5.0)
            with pytest.raises(ValueError, match="no audio"):
                store.extract_signals(row, session, load_settings())

    def test_configured_facecam_reaches_the_visual_step(self, engine: Engine) -> None:
        crop = {"x": 0, "y": 0, "w": 480, "h": 270}
        with Session(engine) as session:
            streamer = Streamer(name="S", channel_id="UCPLACEHOLDER00000000001", handle="s", facecam_crop=crop)
            session.add(streamer)
            session.commit()
            row = Stream(video_id="abc12345678", title="t", streamer_id=streamer.id)

            assert store._facecam_crop(row, session) == crop

    def test_top_moments_are_spread_out(self) -> None:
        values = np.zeros(300, dtype=np.float32)
        values[[100, 101, 200]] = [1.0, 0.9, 0.5]

        assert store.top_moments(values) == [(100, 1.0), (200, 0.5)]

    def test_timestamp_format(self) -> None:
        assert store.format_timestamp(3725) == "01:02:05"


def test_heatmap_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "heatmap.json"
    path.write_text(json.dumps([{"start_time": 0, "end_time": 3, "value": 1}]), encoding="utf-8")

    assert heatmap.heatmap_signal(path, 4).tolist() == [1, 1, 1, 0]
