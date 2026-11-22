# GTA 6 Auto-Clipper

Private tool that turns GTA 6 livestream recordings from approved YouTube streamers into vertical Shorts. A person reviews every clip before it is scheduled for upload.

The build plan is in [docs/BUILD_PROMPTS.md](docs/BUILD_PROMPTS.md). Project rules are in [CLAUDE.md](CLAUDE.md).

## Setup on Windows

1. Install the required programs, then open a new terminal:

   ```powershell
   winget install Python.Python.3.11
   winget install Gyan.FFmpeg
   winget install DenoLand.Deno
   winget install OpenJS.NodeJS.LTS
   ```

   yt-dlp uses Deno to read YouTube pages.

2. Create the Python environment and install the packages:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Set your Anthropic API key:

   ```powershell
   setx ANTHROPIC_API_KEY "your-key-here"
   ```

4. In Google Cloud Console:
   - Create a project.
   - Enable **YouTube Data API v3** and **YouTube Analytics API**.
   - Set up the OAuth consent screen as External and add yourself as a test user.
   - Create an OAuth Client ID of type Desktop app.
   - Save the downloaded file as `data/secrets/client_secret.json`.

5. Edit `config/streamers.yaml`. Replace the placeholders with real channels and set `allows_clipping: true` only for streamers who permit clipping.

6. Create the database and run the tests:

   ```powershell
   python -m clipper init-db
   pytest -q
   ```

## Commands

| Command | Status |
| --- | --- |
| `python -m clipper init-db` | Working |
| `python -m clipper watch` | Working. Add `--loop --interval 600` to keep checking. |
| `python -m clipper process <youtube_url>` | Working. Downloads audio, chat, most-replayed data and a small analysis video. |
| `python -m clipper signals <video_id>` | Working. Scores every second of a downloaded stream and prints its strongest moments. |
| `python -m clipper candidates <video_id>` | Working. Lists the moments picked from a stream. |
| `python -m clipper judge <video_id>` | Working. Transcribes clips, then uses the Claude API, or prepares them for judging in Claude Code when no key is set. |
| `python -m clipper judge-import <video_id>` | Working. Saves decisions written during Claude Code judging. |
| `python -m clipper render <clip_id>` and `render-all <video_id>` | Working. Makes the edited vertical Shorts in `data/renders/`. |
| `python -m clipper add-moment <url> --start HH:MM:SS --end HH:MM:SS` | Working. Clips one known moment at up to 1440p without processing the whole stream. |
| `python -m clipper grab-live <url> --minutes-ago N --length S` | Working. Saves a moment from a stream that is still live. |
| `python -m clipper serve` | Working. Review API on port 8000; run the dashboard with `npm run dev` in `dashboard/`. |
| `python -m clipper schedule` and `upload-due [--live]` | Working. Assigns upload slots and uploads due Shorts; a dry run unless `--live`. |
| `python -m clipper postiz-channels` | Working. Lists Postiz accounts for cross-posting (needs `POSTIZ_API_KEY`). |
| `python -m clipper analytics [--apply]` | Working. Performance report and proposed signal weights. |
| `python -m clipper run [--loop] [--live]` | Working. One full hands-free cycle; see "Running daily". |

## Running daily

`python -m clipper run` does one full cycle:

1. Checks the approved channels for finished GTA 6 streams.
2. Asks YouTube again for most-replayed data on streams from the last 24 hours that had none, and adds only new moments.
3. Moves every stream from an approved streamer on from where it stopped: download, signals, moments, clips, transcripts, judging, rendering. A stream that fails is marked `failed` and the others carry on. Fix it, then run `python -m clipper process <url>` again.
4. Schedules approved clips and runs the upload step. Uploads are only shown, not sent, unless `auto_upload: true` is set in `config/settings.yaml` **and** you add `--live`.
5. Fetches view numbers for Shorts that went public more than 48 hours ago.
6. Lists raw audio, analysis videos and raw clips of streams older than `keep_days` (default 7). Nothing is deleted until you set `cleanup_confirmed: true`. Final renders, chat, transcripts and database rows are always kept.
7. Prints a summary: new streams, clips rendered, clips waiting for review, uploads scheduled.

Without `ANTHROPIC_API_KEY`, clips are prepared in `data/judge_queue/` for judging in Claude Code. The next cycle saves the verdicts it finds there.

Streams added by hand with `process` or `add-moment` from a channel that is not approved in `config/streamers.yaml` are left to the manual commands.

Logs go to `data/logs/clipper.log`, with a new file each day, kept for 30 days.

To keep it running in a terminal, a cycle every 15 minutes:

```powershell
python -m clipper run --loop
```

To run it on a schedule instead:

- **Windows:** `schtasks /Create /TN "GTA6 Clipper" /XML scripts\clipper-task.xml`. It runs one cycle every 15 minutes, hidden, and never starts a second cycle while one is still running. If the project is not in `F:\clipping`, edit the paths in the file first.
- **Linux or macOS:** copy the line in `scripts/crontab.example` into `crontab -e`.

To see what is working and tune the signal weights once 30 Shorts have view numbers:

```powershell
python -m clipper analytics          # report and proposed weights, writes nothing
python -m clipper analytics --apply  # saves the weights, after backing up settings.yaml
```
