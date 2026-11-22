import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

from sqlmodel import Session

from clipper import detector, downloader
from clipper.config import Settings
from clipper.db import Candidate, CandidateStatus, Stream
from clipper.signals.common import MODELS_DIR

logger = logging.getLogger(__name__)

T = TypeVar("T")

WHISPER_DIR = MODELS_DIR / "whisper"
GPU_ERROR_MARKERS = ("cuda", "cublas", "cudnn", "out of memory")
CONFIDENT_LANGUAGE_PROBABILITY = 0.9
MAX_REPEATED_WORDS = 3
MAX_WORD_CHARACTERS = 25

Word = dict[str, Any]


def words_path_for(clip_path: Path) -> Path:
    return clip_path.with_suffix(".words.json")


def transcript_text(words: list[Word]) -> str:
    return " ".join(word["word"] for word in words).strip()


def choose_stream_language(detections: Iterable[tuple[str, float]]) -> str | None:
    """Short noisy clips often get odd guesses, so the whole stream votes."""
    totals: dict[str, float] = defaultdict(float)
    for language, probability in detections:
        totals[language] += probability
    return max(totals, key=totals.get) if totals else None


def language_for_clip(detected: str, probability: float, stream_language: str | None) -> str:
    # A confident result is kept so that an English moment in a Hindi stream stays English.
    if probability >= CONFIDENT_LANGUAGE_PROBABILITY or stream_language is None:
        return detected
    return stream_language


def remove_repetition_loops(words: list[Word]) -> list[Word]:
    """Whisper sometimes repeats one word or stretches a sound forever over game noise."""
    cleaned: list[Word] = []
    repeats = 0
    for word in words:
        text = word["word"]
        if len(text) > MAX_WORD_CHARACTERS or re.search(r"(.{1,3})\1{5,}", text):
            continue
        repeats = repeats + 1 if cleaned and cleaned[-1]["word"] == text else 0
        if repeats < MAX_REPEATED_WORDS:
            cleaned.append(word)
    return cleaned


def _create_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        model_size, device=device, compute_type=compute_type, download_root=str(WHISPER_DIR)
    )


def _has_gpu() -> bool:
    import ctranslate2

    return ctranslate2.get_cuda_device_count() > 0


def _is_gpu_error(error: Exception) -> bool:
    message = str(error).casefold()
    return any(marker in message for marker in GPU_ERROR_MARKERS)


class Transcriber:
    """Uses the graphics card when it works and falls back to the processor when it does not."""

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        self.using_gpu = False
        self.model: Any = None
        if _has_gpu():
            try:
                self.model = _create_model(model_size, "cuda", "float16")
                self.using_gpu = True
            except (RuntimeError, ValueError, OSError) as error:
                logger.warning("Graphics card unavailable for transcription: %s", error)
        if self.model is None:
            self.model = _create_model(model_size, "cpu", "int8")

    def _with_fallback(self, action: Callable[[], T]) -> T:
        try:
            return action()
        except RuntimeError as error:
            if not self.using_gpu or not _is_gpu_error(error):
                raise
            logger.warning("Graphics card failed, switching to the processor: %s", error)
            self.model = _create_model(self.model_size, "cpu", "int8")
            self.using_gpu = False
            return action()

    def detect_language(self, clip_path: Path) -> tuple[str, float]:
        def detect() -> tuple[str, float]:
            # Segments are produced lazily, so this stops after language detection.
            _, info = self.model.transcribe(str(clip_path), vad_filter=True)
            return info.language, float(info.language_probability)

        return self._with_fallback(detect)

    def transcribe(self, clip_path: Path, language: str) -> list[Word]:
        def run() -> list[Word]:
            # A single temperature stops the slow retry loop that took ~20 minutes per clip.
            segments, _ = self.model.transcribe(
                str(clip_path),
                language=language,
                word_timestamps=True,
                vad_filter=True,
                condition_on_previous_text=False,
                beam_size=5,
                temperature=0.0,
            )
            return remove_repetition_loops(
                [
                    {
                        "word": word.word.strip(),
                        "start": round(float(word.start), 3),
                        "end": round(float(word.end), 3),
                    }
                    for segment in segments
                    for word in (segment.words or [])
                    if word.word.strip()
                ]
            )

        return self._with_fallback(run)


def load_transcript(words_path: Path) -> tuple[list[Word], str]:
    saved = json.loads(words_path.read_text(encoding="utf-8"))
    return saved["words"], saved["language"]


def _is_current(words_path: Path, model_size: str) -> bool:
    if not words_path.is_file():
        return False
    return json.loads(words_path.read_text(encoding="utf-8")).get("model") == model_size


def transcribe_clip(clip_path: Path, transcriber: Transcriber, language: str) -> list[Word]:
    words_path = words_path_for(clip_path)
    if _is_current(words_path, transcriber.model_size):
        return load_transcript(words_path)[0]
    words = transcriber.transcribe(clip_path, language)
    saved = {"model": transcriber.model_size, "language": language, "words": words}
    temporary = words_path.with_name(f"{words_path.name}.tmp")
    temporary.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, words_path)
    return words


def _needs_transcript(candidate: Candidate, model_size: str) -> bool:
    if not candidate.raw_clip_path or candidate.rejection_reason:
        return False
    if candidate.status is not CandidateStatus.candidate:
        return False
    current = _is_current(words_path_for(Path(candidate.raw_clip_path)), model_size)
    return candidate.transcript is None or not current


def transcribe_candidates(stream: Stream, session: Session, settings: Settings) -> int:
    model_size = settings.transcription.model_size
    pending = [
        candidate
        for candidate in detector.stream_candidates(stream, session)
        if _needs_transcript(candidate, model_size)
    ]
    count = len(pending)

    def action() -> None:
        if not pending:
            return
        transcriber = Transcriber(model_size)
        detections = {
            candidate.id: transcriber.detect_language(Path(candidate.raw_clip_path))
            for candidate in pending
        }
        stream_language = choose_stream_language(detections.values())
        logger.info("Main stream language: %s", stream_language)
        for candidate in pending:
            clip_path = Path(candidate.raw_clip_path)
            detected, probability = detections[candidate.id]
            language = language_for_clip(detected, probability, stream_language)
            words = transcribe_clip(clip_path, transcriber, language)
            candidate.transcript = transcript_text(words)
            candidate.words_path = str(words_path_for(clip_path))
            session.add(candidate)
            session.commit()

    downloader.run_step(session, stream, "transcribing", "transcribed", action)
    return count
