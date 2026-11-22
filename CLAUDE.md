# GTA 6 Auto-Clipper — Project Context

Private tool that turns long GTA 6 livestream VODs from approved YouTube streamers into vertical Shorts and uploads them to YouTube on a schedule.

## Pipeline
Streamer list → Watcher (RSS) → Download VOD + live chat + heatmap → Signal extraction → Candidate detection → Transcription → AI judge (Claude API) → Render 9:16 Short (layout + captions + hook) → Review dashboard (human approves) → Scheduled upload (YouTube Data API, publishAt) → Analytics → weight tuning

## Stack (locked)
- Python 3.11 core package `clipper/`, CLI with `typer`, config in YAML (`config/`), SQLite via `sqlmodel` at `data/clipper.db`
- yt-dlp (download, live chat replay, heatmap), ffmpeg/ffprobe on PATH
- Signals: numpy, scipy, librosa (loudness), YAMNet (laughter / scream / music classes)
- faster-whisper (word timestamps), Anthropic Python SDK for the AI judge (model from `settings.yaml`, default `claude-sonnet-5-5`)
- Editor: ffmpeg + OpenCV + MediaPipe face detection, captions as `.ass` subtitles burned in
- API for dashboard: FastAPI in `clipper/api.py`
- Dashboard: Next.js (App Router) + TypeScript + Tailwind in `dashboard/`
- Upload/analytics: google-api-python-client, google-auth-oauthlib

## Folder layout
```
config/            streamers.yaml, settings.yaml
clipper/           python package (db.py, config.py, watcher.py, downloader.py,
                   signals/, detector.py, transcribe.py, ai_judge.py, editor/,
                   uploader.py, scheduler.py, analytics.py, pipeline.py, api.py, cli.py)
dashboard/         Next.js review app
data/              (gitignored) vods/, clips/, renders/, clipper.db, secrets/
tests/             pytest
```

## Clip status lifecycle
`candidate → ai_rejected | ai_passed → rendered → approved | rejected → scheduled → published`

## Rules for Claude Code
- Only build what the current prompt asks. No extra features, refactors, or abstractions.
- Pre-approved dependencies: everything listed in "Stack" above. Stop and ask before adding any other dependency.
- Stop and ask before deleting files, changing the DB schema after Phase 0, or touching anything outside this repo.
- Never hardcode secrets. Read `ANTHROPIC_API_KEY` from env; Google OAuth files live in `data/secrets/` (gitignored).
- Never upload to YouTube during development unless the prompt explicitly says so. Uploader must support `--dry-run`.
- Every module gets at least one pytest test. Run `pytest -q` before saying a phase is done.
- Windows-friendly paths (`pathlib`), and escape paths correctly in ffmpeg filter strings.
- End every task with: files changed, commands run, test output, known gaps. Do not start the next phase.
