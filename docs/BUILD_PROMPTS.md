# GTA 6 Auto-Clipper — Claude Code Build Prompts

## Before you start (one time)
1. Install: Python 3.11, Node 20+, ffmpeg (on PATH, check with `ffmpeg -version`), Git.
2. Create an empty folder `gta6-clipper`, open it in VS Code, put `CLAUDE.md` in the root.
3. Set env var `ANTHROPIC_API_KEY` (Anthropic Console).
4. Google Cloud Console: new project → enable **YouTube Data API v3** + **YouTube Analytics API** → OAuth consent screen (External, add yourself as test user) → OAuth Client ID (Desktop app) → download as `data/secrets/client_secret.json`. Also start the **API audit** request early so uploads can be public.
5. Pick a test VOD: any public YouTube livestream recording, 20–60 min, with live chat replay.

Run the prompts **in order, one per session/chat**. After each one: read the summary, run the tests yourself, commit (`git commit -am "phase X"`), then paste the next prompt.

---

## Changes agreed after Phase 0 (these override the prompts below)

Goal: the channel must be able to earn money, and the tool must catch visual moments, including silly gameplay and facecam reactions that chat and audio miss.

- **Setup:** the Google API audit is no longer needed for public uploads. Install Deno for yt-dlp.
- **Phase 1:** also download one small low-resolution, video-only copy of the full stream for visual analysis. Keep it until the Phase 10 cleanup, which asks before deleting anything. Clip downloads stay limited to the chosen time ranges.
- **Phase 2:** add per-second visual signals using OpenCV and MediaPipe: `facecam_reaction` (sudden expression or movement) and `gameplay_action` (sudden motion or scene change). Add them to `signals.npz` and to the settings weights.
- **Phase 3:** reserve some of the `top_k` places for the strongest visual-only moments, so quiet visual moments are not buried by chat and audio scores.
- **Phase 4:** send Claude frames from each clip, with extra frames around the peak and separate facecam crops. Do not use forced `tool_choice`, because `claude-sonnet-5-5` rejects it. Use strict tools or structured outputs. The judge must flag standalone cutscenes, story spoilers, and graphic violence in the first 7 seconds.
- **Phase 8:** update quota handling: `videos.insert` costs 1 unit from a separate bucket of 100 per day.
- **Phases 5-6, viral editing:** build an edit plan for each Short: remove dead air with jump cuts, combine the best beats into one story, open on the strongest moment, add replays or zooms on the payoff, make the ending loop when it fits, and use captions that work on mute. Keep Shorts under 60 seconds, because a claimed Short over one minute is blocked.
- **Copyright-safe extras:** use original text jokes, graphics and AI voice, plus sound or music only from properly licensed sources. Do not paste in meme clips, TV or film footage, or popular songs. They can add copyright claims and do not make reused footage original.
- **Trend tracking:** collect popular short gaming videos with the YouTube API each day, give Claude a short brief on current hooks and formats, and combine that with this channel's own retention data from Phase 9. Learn formats; never copy other creators' content.
- **Upgrades from open-source projects (built 2026-11-22):** scene-aware layout per clip section (idea from ClipsAI), live-stream grabbing and a browser-login option (yt-dlp), Postiz cross-posting in dry-run by default, damping of chat floods and automatic dead-air cuts (ideas from ClipMint), packaging rules from ClipMint's growth notes, and faster speech recognition. Considered and not used: the ClipsAI library itself (unmaintained since January 2024, heavy dependencies), MoviePy (slower than ffmpeg), PySceneDetect (current scene detection is enough), Parakeet speech (no Urdu or Hindi), and Ollama (too slow on this PC; revisit with a GPU). OpenShorts could not be downloaded.
- **Viral editing style (decided 2026-11-22, see docs/VIRAL_SHORTS_RESEARCH.md):** pick clips for the streamer's reaction, start no more than 2-3 s before it, 12-35 s long, reaction view with the camera filling most of the screen, 1-2 word captions with censored swearing, action captions, a big hook with no box, punch zooms, a payoff flash, about -11 LUFS, and short casual titles with emoji. Subtitle-style story boxes are dropped.
- **Storyline and AI voice (decided):** every Short gets an AI-written storyline with AI voice commentary, built into the edit, so it is more than a captioned clip. The voice provider is chosen when that phase starts, and any new dependency needs approval first.

---

## Prompt 0 — Scaffold, config, database

```
Read CLAUDE.md first. This is a new empty repo.

Task: scaffold the project skeleton only.
1. git init, .gitignore (data/, .venv/, node_modules/, .env, __pycache__/), requirements.txt with the Python deps from CLAUDE.md, README with setup steps.
2. config/streamers.yaml: list of streamers with fields: name, channel_id, handle, allows_clipping (bool), facecam_crop (optional x,y,w,h), notes. Add 2 placeholder entries.
3. config/settings.yaml: title keywords ["GTA 6","GTA VI","GTA6","Leonida","Vice City"], signal weights (chat_velocity 0.30, chat_keywords 0.15, loudness 0.20, laughter 0.15, heatmap 0.20), chat keyword weights (💀, LMAO, LOL, CLIP IT, CLIP THAT, NO WAY, W, L, 😭, BRO, BRUH, KEKW, OMEGALUL), candidate settings (top_k 15, min_gap_s 60, pre_s 25, post_s 8), ai_min_score 7, clip length 20–45s, upload slots in Asia/Karachi time ["05:00","07:30","23:30"], max_uploads_per_day 5, quota_units_per_upload 1600, daily_quota 10000, anthropic model "claude-sonnet-5-5".
4. clipper/config.py: load and validate both YAML files with pydantic models.
5. clipper/db.py: SQLModel tables Streamer, Stream (youtube video_id unique, title, duration, status, paths), Candidate (stream_id, peak_t, start_s, end_s, signal_scores JSON, total_score, ai_score, category, title, hook, description, transcript, status per CLAUDE.md lifecycle, render_path), Upload (candidate_id, yt_video_id, publish_at, status), Metric (upload_id, fetched_at, views, avg_view_pct, likes). init_db() function.
6. clipper/cli.py with typer: `init-db` command working; stub commands `watch`, `process`, `render`, `upload-due`, `analytics`, `serve` that print "not implemented".
7. tests for config loading and db init.

Done when: `python -m clipper init-db` creates data/clipper.db, `pytest -q` passes.
Stop and ask before adding any dependency not in CLAUDE.md. Do not implement any other phase.
```

---

## Prompt 1 — Watcher + downloader

```
Read CLAUDE.md. Phase 0 is done (config, db, cli exist).

Task: build clipper/watcher.py and clipper/downloader.py.

Watcher:
- For each streamer in streamers.yaml where allows_clipping is true, fetch the channel RSS feed https://www.youtube.com/feeds/videos.xml?channel_id=<id> (no API key, no quota).
- New video whose title matches any settings title keyword (case-insensitive) → use yt-dlp metadata (no download) to check it is a finished livestream (was_live / live_status == "was_live") → insert Stream row with status "queued". Skip duplicates.
- CLI: `python -m clipper watch` (one pass) and `--loop --interval 600`.

Downloader (yt-dlp Python API, not subprocess):
- download_audio(stream): best audio → data/vods/<video_id>/audio.m4a, plus 16 kHz mono WAV via ffmpeg for analysis.
- download_chat(stream): live chat replay (subtitleslangs ["live_chat"], skip video) → live_chat.json.
- fetch_heatmap(stream): info_dict["heatmap"] (list of start_time/end_time/value) → heatmap.json; store None if absent (it can appear hours later; add re-fetch function).
- download_segment(stream, start_s, end_s): video only for that time range at ≤1080p (use download_ranges / force_keyframes_at_cuts) → data/clips/<video_id>/<start>_<end>.mp4. Never download the full video.
- Update Stream.status at each step; retries with backoff on network errors.
- CLI: `python -m clipper process <youtube_url>` runs: register stream → audio → chat → heatmap (no detection yet).

Tests: RSS parsing and keyword matching with a saved sample XML fixture (no network in tests).

Done when: `python -m clipper process <my test VOD url>` produces audio.wav, live_chat.json, heatmap.json (or logs none) and `pytest -q` passes. Report file sizes and durations.
Stop and ask before adding dependencies. Do not build detection yet.
```

---

## Prompt 2 — Signal extraction

```
Read CLAUDE.md. Phase 1 done: data/vods/<video_id>/ contains audio.wav (16 kHz mono), live_chat.json, heatmap.json.

Task: build clipper/signals/ — each function returns a numpy array with one value per second of the stream, normalized to 0–1 (robust: clip at 99th percentile), same length = stream duration in seconds.

1. signals/chat.py
   - Parse yt-dlp live_chat.json (one JSON object per line). Timestamp: replayChatItemAction.videoOffsetTimeMsec. Text: actions[].addChatItemAction.item.liveChatTextMessageRenderer.message.runs (join "text" and emoji shortcuts). Ignore paid/membership items. Open my real file first and confirm the structure before writing the parser.
   - chat_velocity: messages per second, smoothed with 10 s rolling window, then z-score vs a rolling 10-minute baseline (spikes relative to the stream's normal pace), negatives → 0.
   - chat_keywords: weighted keyword hits per second (weights from settings), case-insensitive, smoothed 10 s.
   - Also save a function to return raw messages in a time range (needed later by the AI judge).
2. signals/audio.py — loudness: RMS in 1 s windows with librosa, in dB, then z-score vs rolling 5-minute baseline, negatives → 0.
3. signals/laughter.py — run YAMNet on the WAV (0.96 s frames), output per-second scores for laughter-related classes (Laughter, Giggle, Belly laugh, Chuckle/chortle), scream-related classes (Screaming, Shout, Yell) combined as max, and a separate music score (Music class). Pick the YAMNet runtime that installs cleanly on Windows; if none does, stop and tell me the options.
4. signals/heatmap.py — expand heatmap segments to per-second values; zeros if absent.
5. Cache all arrays to data/vods/<video_id>/signals.npz so reruns are instant.
6. CLI: `python -m clipper signals <video_id>` prints each signal's top 5 seconds as HH:MM:SS.

Tests: chat parser on a small fixture file, normalization length/shape checks, heatmap expansion.

Done when: command runs on my test VOD and prints top moments per signal, and `pytest -q` passes. Tell me the runtime for the full VOD.
Stop and ask before adding dependencies beyond CLAUDE.md.
```

---

## Prompt 3 — Candidate detector + raw clip cut

```
Read CLAUDE.md. Phase 2 done: signals.npz per stream with chat_velocity, chat_keywords, loudness, laughter, music, heatmap.

Task: build clipper/detector.py.
1. total_score per second = weighted sum using settings weights. If a signal is all zeros/missing (e.g. no heatmap), drop it and renormalize the remaining weights.
2. Light smoothing (5 s), then find peaks (scipy.signal.find_peaks) and apply non-max suppression with min_gap_s.
3. Keep top_k peaks. For each: start = peak - pre_s, end = peak + post_s, clamped to stream bounds.
4. Reject candidates where mean music score in the window > 0.5 (Content ID risk) — mark reason.
5. Save as Candidate rows (status "candidate", signal_scores JSON with each signal's mean in the window).
6. For each candidate call downloader.download_segment with 5 s extra padding on both sides (the AI judge will refine boundaries).
7. Wire into `python -m clipper process <url>` after the signals step.
8. CLI `python -m clipper candidates <video_id>` prints a table: rank, timestamp, total score, top contributing signal.

Tests: synthetic signals with known spikes → detector returns those peaks, respects min gap, drops music windows.

Done when: process on my test VOD ends with ~15 raw clips in data/clips/<video_id>/ and the candidates table prints. pytest passes. I will watch the clips and tell you if timing is off.
Do not build transcription or editing yet.
```

---

## Prompt 4 — Transcription + AI judge

```
Read CLAUDE.md. Phase 3 done: Candidate rows with raw padded clip files.

Task: build clipper/transcribe.py and clipper/ai_judge.py.

transcribe.py:
- faster-whisper, model size from settings (default "small", device auto, compute_type int8 on CPU / float16 on CUDA), word_timestamps=True, vad_filter=True, language auto.
- transcribe_clip(path) → list of words {word, start, end} relative to the clip file; store JSON next to the clip and full text in Candidate.transcript.

ai_judge.py:
- For each candidate: send the transcript with word timings, ~40 chat messages sampled from the window (chat.py range function), signal scores, streamer name, stream title.
- Use the Anthropic SDK (model from settings). Force structured output via a tool definition, validate with pydantic:
  {virality_score 1-10, category one of [first_reaction, rage_fail, funny_glitch, police_chaos, npc_moment, streamer_vs_chat, wholesome, other], start_s, end_s (relative to clip file, final length 20–45 s, start just before the setup, end right after the punchline/reaction, never mid-word), hook (max 7 words, on-screen text), title (max 70 chars, no clickbait lies, include "GTA 6"), description (1–2 lines), reason (one sentence)}
- System prompt: you are a short-form editor for GTA 6 streamer clips; score how likely a cold viewer keeps watching past 3 seconds and rewatches; first-time reactions to GTA 6 content score high in launch week; boring, unclear-without-context, or talking-only moments score low.
- Snap start/end to the nearest word boundaries from the transcript.
- Score >= ai_min_score → status ai_passed, else ai_rejected. Save all fields.
- Retry on API errors, log token usage and cost estimate per stream.

CLI: `python -m clipper judge <video_id>` and add both steps to `process`.
Tests: pydantic validation, boundary snapping, mock the Anthropic client (no real API calls in tests).

Done when: judge runs on my test VOD, prints a table of score/category/hook/title per candidate, and pytest passes.
```

---

## Prompt 5 — Editor part 1: 9:16 layout

```
Read CLAUDE.md. Phase 4 done: ai_passed candidates with refined start_s/end_s and word timestamps.

Task: build clipper/editor/layout.py and clipper/editor/render.py (layout only, no captions yet).

1. detect_facecam(clip_path): sample ~30 frames, run MediaPipe face detection, find a face box that stays in nearly the same place across frames, expand it to the facecam rectangle (look for the static rectangle border around it; fall back to face box padded 80%). Return x,y,w,h or None. If streamers.yaml has facecam_crop for that streamer, use it instead and skip detection. Cache result per streamer in the DB/config cache.
2. Layouts at 1080x1920, 30 fps:
   - facecam: facecam scaled to fill top 640 px (crop to fit), gameplay below in 1280 px area, center crop of the source with facecam region excluded where possible.
   - no facecam: gameplay center-cropped to 9:16 over a blurred, scaled copy of the full frame as background.
3. render_base(candidate): trim to start_s/end_s, apply layout, H.264 (libx264 -preset veryfast -crf 20), AAC 160k, output data/renders/<candidate_id>_base.mp4.
4. CLI `python -m clipper render <candidate_id>` and `render-all <video_id>`.

Tests: layout math (crop rectangles stay inside the frame for 16:9 1080p and 720p sources), facecam fallback returns None on a black test frame.

Done when: renders for my test VOD look right in a video player. Save 3 still frames per render to data/renders/previews/ so I can check them. pytest passes.
```

---

## Prompt 6 — Editor part 2: captions, hook, zooms, audio, credit

```
Read CLAUDE.md. Phase 5 done: render_base produces the 9:16 video.

Task: build clipper/editor/captions.py and extend render.py to produce the final Short.

1. Captions (.ass file generated from word timestamps, shifted to the trimmed clip):
   - 2–3 words per line, uppercase, bold font (Montserrat ExtraBold if installed, fallback Arial Black), white with 6 px black outline, the currently spoken word highlighted yellow (#FFD400).
   - Position: horizontal center, at the seam between facecam and gameplay (y≈640) for facecam layout, lower third for no-facecam layout.
2. Hook text: candidate.hook shown 0–2.0 s, top area, large, white on semi-transparent black box, with a small pop-in scale.
3. Credit tag: "🎥 @<handle>" small, bottom-left, whole clip (use streamer handle from config).
4. Zoom punches: on the 2 loudest seconds inside the clip (from loudness signal), 1.10x zoom in over 0.15 s, hold 0.6 s, back out.
5. Audio: loudnorm to -14 LUFS, true peak -1 dB.
6. Final output data/renders/<candidate_id>.mp4, update Candidate.render_path, status "rendered".
7. Make sure paths with spaces/backslashes work in the ffmpeg subtitles filter on Windows.

Tests: .ass generation (timing shift, word grouping, highlight tags), zoom window selection.

Done when: `python -m clipper render-all <video_id>` makes finished Shorts for my test VOD and `pytest -q` passes. Tell me the render time per clip.
```

---

## Prompt 7 — Review API + Next.js dashboard

```
Read CLAUDE.md. Phases 0–6 done: rendered clips exist with status "rendered".

Task: review dashboard.

Backend clipper/api.py (FastAPI, `python -m clipper serve` on port 8000, CORS for localhost:3000):
- GET /clips?status=rendered → list with id, streamer, stream title, ai_score, category, hook, title, description, transcript, durations, video URL.
- GET /media/{candidate_id} → stream the mp4 with HTTP range support.
- POST /clips/{id}/approve, /reject
- PATCH /clips/{id} → edit title, description, hook.
- POST /clips/{id}/retrim {start_delta, end_delta} (±seconds) → re-render in a background task, status back to "rendered" when done.
- GET /schedule → upcoming scheduled uploads. GET /stats → counts per status.

Frontend dashboard/ (Next.js App Router, TypeScript, Tailwind, API base URL from env):
- Review page: grid of 9:16 video cards (autoplay muted on hover), score badge, category, editable title/hook/description, buttons Approve / Reject / Start −2s / Start +2s / End −2s / End +2s. Keyboard shortcuts: A approve, R reject, arrow keys move between clips.
- Schedule page: list of scheduled uploads with publish time in Asia/Karachi.
- Simple header with status counts. Dark theme. No auth, no extra pages.

Done when: both servers run, I can approve/reject/edit/retrim a clip from the browser, `pytest -q` passes (add API tests with TestClient), and `npm run build` succeeds.
Do not add authentication or features not listed.
```

---

## Prompt 8 — YouTube uploader + scheduler

```
Read CLAUDE.md. Phase 7 done: approved clips have status "approved".

Task: build clipper/uploader.py and clipper/scheduler.py.

uploader.py:
- OAuth installed-app flow using data/secrets/client_secret.json, token saved to data/secrets/token.json, auto refresh. Scopes: youtube.upload, youtube.readonly, yt-analytics.readonly.
- upload(candidate, publish_at): videos.insert resumable upload, snippet {title (+ " #shorts" if fits), description (hook line, "🎥 Clip from @handle — go watch the full stream: https://youtube.com/watch?v=<video_id>", hashtags #GTA6 #GTAVI #Shorts), tags [GTA 6, GTA VI, Vice City, streamer name], categoryId 20}, status {privacyStatus "private", publishAt ISO UTC, selfDeclaredMadeForKids false}.
- --dry-run prints exactly what would be sent and uploads nothing. Dry-run is the default unless --live is passed.
- Track quota use per day in DB (quota_units_per_upload from settings); refuse when over daily_quota.

scheduler.py:
- assign_slots(): take approved clips ordered by ai_score, assign the next free slots from settings (Asia/Karachi, convert to UTC), max_uploads_per_day, and never 2 clips from the same streamer back-to-back. Status → "scheduled" with publish_at.
- upload_due(): upload scheduled clips whose publish_at is within the next 24 h (YouTube publishes them itself at publish_at). Store yt_video_id, status "published" once uploaded.
- CLI: `python -m clipper schedule`, `python -m clipper upload-due [--live]`.

Tests: slot assignment (timezones, per-day cap, streamer spacing), quota guard, dry-run builds the correct request body (mock Google client).

Done when: dry run on my approved clips prints the full schedule and request bodies, pytest passes. Then STOP. I will run the first --live upload myself.
```

---

## Prompt 9 — Analytics + weight tuning

```
Read CLAUDE.md. Phase 8 done: uploads have yt_video_id.

Task: build clipper/analytics.py.
1. fetch_metrics(): for uploads older than 48 h, call YouTube Analytics API (views, averageViewPercentage, likes, shares) per video, store Metric rows. Run daily; skip already-fresh rows.
2. report(): table of performance by category, by streamer, and correlation between each signal score and views (Spearman). CLI `python -m clipper analytics`.
3. suggest_weights(): once there are at least 30 published clips, fit a simple non-negative regression of log(views) on signal scores, blend 70% current / 30% fitted weights, print the proposal. Only write to settings.yaml when I pass --apply (back up the old file first).

Tests: correlation and weight-blend math on synthetic data, never writes without --apply.

Done when: `python -m clipper analytics` runs (works with zero data too), pytest passes.
```

---

## Prompt 10 — Full automation run

```
Read CLAUDE.md. All phases 0–9 are built.

Task: make the whole thing run hands-free except for my approval.
1. clipper/pipeline.py: run_cycle() = watch → for each queued stream: audio, chat, heatmap, signals, detect, cut, transcribe, judge, render → schedule approved clips → upload_due --live (only if settings.auto_upload is true, default false) → fetch metrics. Each stage resumable from Stream/Candidate status; one stream failing must not stop others; log to data/logs/ with daily rotation.
2. Re-fetch heatmap for streams processed in the last 24 h that had none; if it arrives, re-score and add new candidates only (do not duplicate).
3. Disk cleanup: delete raw audio/clips of streams older than settings.keep_days (default 7) but keep final renders and DB rows. Ask me before running cleanup the first time.
4. `python -m clipper run --loop` (every 15 min) and a scripts/ folder with a Windows Task Scheduler XML + a cron line example, plus README section "Running daily".
5. A Telegram-free simple notification: print a summary per cycle (new streams, clips rendered, clips waiting for review, uploads scheduled).

Done when: one full cycle on my test VOD runs end-to-end with --dry-run uploads, pytest passes, README updated. Report the total time for one VOD.
Stop and ask before deleting anything.
```

---

## Fix-it prompt (use any time something breaks)

```
Read CLAUDE.md. Problem: [paste the exact error or describe what looks wrong, e.g. "captions are 0.5 s late" / "facecam crop cuts the head"].
File(s) involved: [path].
Command that shows it: [command].
Find the root cause, fix only that, add a test that would have caught it, run pytest -q, and report the cause in 2 sentences. Do not refactor anything else.
```
