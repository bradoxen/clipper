import shutil
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
from scipy.stats import spearmanr
from sqlalchemy.engine import Engine
from sqlmodel import Session, select
from typer.testing import CliRunner

from clipper import analytics, db, downloader
from clipper.cli import app
from clipper.config import SETTINGS_PATH, load_settings
from clipper.db import Candidate, CandidateStatus, Metric, Stream, Streamer, Upload, get_engine, init_db

NOW = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
runner = CliRunner()


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database_engine = get_engine(init_db(tmp_path / "test.db"))
    yield database_engine
    database_engine.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    with Session(engine) as database_session:
        yield database_session


def add_stream(session: Session, name: str = "Streamer A") -> Stream:
    compact = name.replace(" ", "")
    streamer = Streamer(name=name, channel_id=f"UC{compact[:22]:_<22}", handle=compact)
    session.add(streamer)
    session.commit()
    stream = Stream(video_id=f"{compact[:11]:_<11}", title="GTA 6 stream", streamer_id=streamer.id)
    session.add(stream)
    session.commit()
    return stream


def add_upload(
    session: Session, stream: Stream, video_id: str, publish_at: datetime,
    scores: dict[str, float] | None = None, category: str = "funny",
) -> Upload:
    candidate = Candidate(
        stream_id=stream.id, peak_t=10, start_s=0, end_s=20, total_score=0.5,
        signal_scores=scores or {}, category=category, status=CandidateStatus.published,
    )
    session.add(candidate)
    session.commit()
    upload = Upload(candidate_id=candidate.id, yt_video_id=video_id, publish_at=publish_at, status="published")
    session.add(upload)
    session.commit()
    return upload


def add_metric(session: Session, upload: Upload, views: int, fetched_at: datetime = NOW) -> None:
    session.add(Metric(upload_id=upload.id, fetched_at=fetched_at, views=views, avg_view_pct=70.0, likes=3, shares=1))
    session.commit()


def synthetic_clips(count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Views driven by laughter (strongly) and loudness (weakly); heatmap is always missing."""
    rng = np.random.default_rng(seed)
    names = list(analytics.SIGNAL_NAMES)
    scores = rng.uniform(0, 1, size=(count, len(names)))
    scores[:, names.index("heatmap")] = 0.0
    log_views = 3.0 * scores[:, names.index("laughter")] + 1.0 * scores[:, names.index("loudness")]
    views = np.expm1(5 + log_views + rng.normal(0, 0.05, count))
    return scores, views


def test_spearman_matches_scipy_on_synthetic_data_with_ties() -> None:
    rng = np.random.default_rng(1)
    x = np.round(rng.uniform(0, 1, 50), 1)
    y = x * 1000 + rng.normal(0, 200, 50)

    assert analytics.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)


def test_spearman_is_none_without_enough_variation() -> None:
    assert analytics.spearman([1, 2], [3, 4]) is None
    assert analytics.spearman([0.5, 0.5, 0.5], [1, 2, 3]) is None
    assert analytics.spearman([1, 2, 3], [9, 6, 1]) == pytest.approx(-1.0)


def test_fit_weights_finds_the_signals_that_drive_views() -> None:
    current = load_settings().signal_weights.model_dump()
    scores, views = synthetic_clips(60)

    fitted = analytics.fit_weights(current, scores, views)

    assert sum(fitted.values()) == pytest.approx(1.0)
    assert fitted["laughter"] > fitted["loudness"] > 0
    assert fitted["laughter"] / fitted["loudness"] == pytest.approx(3.0, rel=0.1)
    # No clip had heatmap data, so there is no evidence to move its weight.
    assert fitted["heatmap"] == pytest.approx(current["heatmap"])
    for name in ("chat_velocity", "chat_keywords", "facecam_reaction", "gameplay_action"):
        assert fitted[name] < 0.02


def test_blend_weights_keeps_70_percent_of_current() -> None:
    current = {"a": 0.5, "b": 0.3, "c": 0.2}
    fitted = {"a": 0.0, "b": 0.0, "c": 1.0}

    blended = analytics.blend_weights(current, fitted)

    assert blended == {"a": 0.35, "b": 0.21, "c": 0.44}
    assert sum(blended.values()) == pytest.approx(1.0, abs=1e-9)


def test_round_weights_always_adds_up_to_one() -> None:
    rounded = analytics.round_weights({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})

    assert abs(sum(rounded.values()) - 1.0) < 1e-9


def _fill_published_clips(session: Session, count: int) -> None:
    stream = add_stream(session)
    scores, views = synthetic_clips(count)
    for index in range(count):
        clip_scores = dict(zip(analytics.SIGNAL_NAMES, map(float, scores[index])))
        upload = add_upload(session, stream, f"vid{index:08d}", NOW - timedelta(days=5), clip_scores)
        add_metric(session, upload, int(views[index]))


def test_suggest_weights_needs_30_clips(session: Session, tmp_path: Path) -> None:
    _fill_published_clips(session, 29)

    suggestion = analytics.suggest_weights(session, load_settings(), apply=True, settings_path=tmp_path / "x.yaml")

    assert suggestion.proposed is None
    assert "30" in analytics.format_suggestion(suggestion)
    assert not (tmp_path / "x.yaml").exists()


def test_suggest_weights_never_writes_without_apply(session: Session, tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.yaml"
    shutil.copy2(SETTINGS_PATH, settings_path)
    original = settings_path.read_bytes()
    _fill_published_clips(session, 40)

    suggestion = analytics.suggest_weights(session, load_settings(settings_path), settings_path=settings_path)

    assert suggestion.proposed is not None and not suggestion.applied
    assert settings_path.read_bytes() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["settings.yaml", "test.db"]
    assert "--apply" in analytics.format_suggestion(suggestion)


def test_suggest_weights_with_apply_backs_up_then_writes(session: Session, tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.yaml"
    shutil.copy2(SETTINGS_PATH, settings_path)
    original = settings_path.read_text(encoding="utf-8")
    _fill_published_clips(session, 40)

    suggestion = analytics.suggest_weights(
        session, load_settings(settings_path), apply=True, settings_path=settings_path, now=NOW
    )

    assert suggestion.applied
    assert suggestion.backup_path.read_text(encoding="utf-8") == original
    assert load_settings(settings_path).signal_weights.model_dump() == pytest.approx(suggestion.proposed)
    new_text = settings_path.read_text(encoding="utf-8")
    assert "# Must add up to 1.0." in new_text
    assert new_text.count("\n") == original.count("\n")


def test_replace_signal_weights_refuses_a_missing_weight() -> None:
    with pytest.raises(analytics.AnalyticsError, match="laughter"):
        analytics.replace_signal_weights("signal_weights:\n  loudness: 1.0\n", {"loudness": 0.5, "laughter": 0.5})


def test_report_groups_by_category_and_streamer(session: Session) -> None:
    stream_a, stream_b = add_stream(session, "Streamer A"), add_stream(session, "Streamer B")
    for index, (stream, category, views, laughter) in enumerate(
        [(stream_a, "funny", 1000, 0.9), (stream_a, "rage", 100, 0.2), (stream_b, "funny", 500, 0.5)]
    ):
        upload = add_upload(session, stream, f"vid{index:08d}", NOW - timedelta(days=5), {"laughter": laughter}, category)
        add_metric(session, upload, views - 50, fetched_at=NOW - timedelta(days=1))
        add_metric(session, upload, views, fetched_at=NOW)

    result = analytics.report(session)

    assert result.clip_count == 3
    assert [(group.name, group.clips, group.mean_views) for group in result.by_category] == [
        ("funny", 2, 750.0), ("rage", 1, 100.0)
    ]
    assert [group.name for group in result.by_streamer] == ["Streamer A", "Streamer B"]
    assert result.correlations["laughter"] == pytest.approx(1.0)
    assert result.correlations["heatmap"] is None
    assert "By streamer" in analytics.format_report(result)


def test_report_with_no_data(session: Session) -> None:
    result = analytics.report(session)

    assert result.clip_count == 0
    assert "No published clips" in analytics.format_report(result)


class FakeAnalyticsService:
    def __init__(self) -> None:
        self.queries: list[dict[str, Any]] = []

    def reports(self) -> "FakeAnalyticsService":
        return self

    def query(self, **kwargs: Any) -> Any:
        self.queries.append(kwargs)
        response = {
            "columnHeaders": [{"name": name} for name in analytics.METRIC_NAMES],
            "rows": [[1234, 81.5, 40, 7]],
        }
        return types.SimpleNamespace(execute=lambda: response)


def test_fetch_metrics_only_asks_for_uploads_older_than_48_hours(session: Session) -> None:
    stream = add_stream(session)
    old = add_upload(session, stream, "old00000000", NOW - timedelta(hours=49))
    add_upload(session, stream, "new00000000", NOW - timedelta(hours=47))
    fresh = add_upload(session, stream, "fresh000000", NOW - timedelta(days=4))
    add_metric(session, fresh, 10, fetched_at=NOW - timedelta(hours=2))
    service = FakeAnalyticsService()

    stored = analytics.fetch_metrics(session, load_settings(), now=NOW, service=service)

    assert stored == 1
    assert [query["filters"] for query in service.queries] == ["video==old00000000"]
    assert service.queries[0]["metrics"] == "views,averageViewPercentage,likes,shares"
    metric = session.exec(select(Metric).where(Metric.upload_id == old.id)).one()
    assert (metric.views, metric.avg_view_pct, metric.likes, metric.shares) == (1234, 81.5, 40, 7)


def test_fetch_metrics_with_nothing_due_needs_no_google_login(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise AssertionError("should not log in")

    monkeypatch.setattr(analytics, "build_analytics_service", fail)

    assert analytics.fetch_metrics(session, load_settings(), now=NOW) == 0


def test_missing_google_token_gives_a_clear_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_uploader = types.SimpleNamespace(
        TOKEN_PATH=tmp_path / "token.json",
        get_credentials=lambda: pytest.fail("must not open the browser login"),
    )
    monkeypatch.setitem(sys.modules, "clipper.uploader", fake_uploader)

    with pytest.raises(analytics.AnalyticsError, match="No Google login saved yet"):
        analytics.build_analytics_service()


def test_analytics_command_works_with_zero_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", tmp_path / "data" / "clipper.db")
    monkeypatch.setattr(downloader, "check_required_tools", lambda: None)
    before = SETTINGS_PATH.read_bytes()

    result = runner.invoke(app, ["analytics"])

    assert result.exit_code == 0, result.output
    assert "Metrics fetched: 0" in result.output
    assert "No published clips" in result.output
    assert "Weight tuning starts at 30" in result.output
    assert SETTINGS_PATH.read_bytes() == before
