# Planning Center EG Track Sync (`pco_eg_sync.py`)

A standalone `uv` Python script that takes any Planning Center Services plan URL, fetches all Electric Guitar practice tracks (`.m4a`, `.mp4`, `.mp3`, etc.) directly from Planning Center's media playlist, and saves them in setlist order:

```text
<output_dir>/<Service_Date>_<Service_Name>/<Order>_<Song_Title>/<Order>_<Song_Title>_<Track>.m4a
```

Example (from the current working directory):
```text
./2026-12-23_24_Christmas_Eve/05_O_Holy_Night/05_O_Holy_Night_EG1.m4a
```

## Quick Start

Because the script includes PEP 723 inline metadata (`# /// script`), run it directly with `uv` (or `./pco_eg_sync.py`):

```bash
# Download every Electric Guitar track for a service into the current directory
uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152

# Download into a specific folder
uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 -o ~/Music/PlanningCenter

# Download a single song only
uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 --song "O Holy Night"

# Preview planned folders and filenames without downloading
uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 --dry-run
```

## How Login Works

- **First run:** If Playwright Chromium isn't installed yet, the script installs it automatically, then opens a browser window to Planning Center so you can sign in once.
- **Future runs:** Your session is persisted in `~/.config/pco-eg-sync/browser-profile`, so future runs work headlessly with no login prompt. If your session ever expires, the browser window reopens automatically for sign-in.

## How It Fetches Tracks

1. Reads plan metadata (`plan_title`, `dates`, `service_type_id`) from `/plans/<plan_id>.json`.
2. Reads the exact ordered setlist and tracks from `/service_types/<service_type_id>/plans/<plan_id>/media_player`.
3. Filters for Electric Guitar tracks (`EG`, `EG 1`, `EG2`, `Electric Guitar`, etc., skipping `AG` by default).
4. Resolves each track's `/files/previews/<id>` endpoint to its signed media URL and downloads all tracks concurrently into setlist-numbered folders.

## Useful Flags

- `-o`, `--output-dir PATH` — Base output directory (defaults to the current working directory).
- `--song SUBSTRING` — Filter to matching song title(s).
- `--include-ag` — Also include Acoustic Guitar (`AG`) tracks.
- `--all-tracks` — Download every track on each song without filtering for Electric Guitar.
- `--force` — Overwrite files that already exist (otherwise existing files are skipped).
- `--dry-run` — Preview output paths and summary table without downloading.
- `--workers N` — Concurrent download threads (default: `4`).
- `--headed` — Show the browser window even when already signed in.
- `--profile-dir PATH` — Custom browser profile directory (default: `~/.config/pco-eg-sync/browser-profile`).
