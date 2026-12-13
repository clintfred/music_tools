#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "playwright>=1.49",
# ]
# ///
"""Standalone Planning Center Electric Guitar (EG) practice track downloader.

Point directly at any Planning Center Services plan URL:
    uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152
    uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 --song "O Holy Night"
    uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 -o ~/Music/PlanningCenter
    uv run pco_eg_sync.py https://services.planningcenteronline.com/plans/90617152 --dry-run

On the first run, a browser window opens so you can sign in to Planning Center.
Your session is saved locally (~/.config/pco-eg-sync/browser-profile) so future
runs work headlessly with no login prompt.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

AUDIO_VIDEO_EXTS = {".m4a", ".mp4", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".mov"}
PCO_ORIGIN = "https://services.planningcenteronline.com"
DEFAULT_PROFILE_DIR = Path.home() / ".config" / "pco-eg-sync" / "browser-profile"

# Matches Electric Guitar labels (e.g. "Guitar: EG 1", "EG2", "Electric Guitar", "Elec Gtr")
EG_INCLUDE_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(eg\s*\d*|e\.?g\.?\s*\d*|electric(?:\s+guitar)?|elec\s*gtr)(?:$|[^a-z0-9])"
)
# Matches Acoustic Guitar labels (excluded by default)
AG_EXCLUDE_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(ag\s*\d*|a\.?g\.?\s*\d*|acoustic(?:\s+guitar)?)(?:$|[^a-z0-9])"
)
PLAN_ID_RE = re.compile(r"/plans/(\d+)")


@dataclass
class TrackTask:
    order: int
    song_title: str
    label: str
    url: str | None
    local_path: str | None
    dest_path: Path


@dataclass
class TrackResult:
    order: int
    song_title: str
    label: str
    status: str
    dest_path: Path | None
    size_bytes: int | None = None
    detail: str = ""


def sanitize_segment(text: str) -> str:
    """Convert arbitrary text into a clean, filesystem-safe path segment."""
    cleaned = text.strip()
    cleaned = cleaned.replace("&", "and")
    cleaned = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.-")
    return cleaned or "Untitled"


def format_service_date(raw_date: str) -> str:
    """Turn PCO date strings like 'December 23 & 24, 2026' into '2026-12-23_24'."""
    text = raw_date.strip()
    # Multi-day in same month: "December 23 & 24, 2026" or "Dec 23-24, 2026"
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})\s*(?:&|-|,)\s*(\d{1,2}),\s*(\d{4})", text)
    if m:
        month_name, d1, d2, year = m.groups()
        for fmt in ("%B", "%b"):
            try:
                month_num = datetime.strptime(month_name, fmt).month
                return f"{year}-{month_num:02d}-{int(d1):02d}_{int(d2):02d}"
            except ValueError:
                continue

    # Single day: "December 23, 2026" or "Dec 23, 2026"
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return sanitize_segment(text)


def is_electric_guitar_track(label: str, include_ag: bool = False) -> bool:
    """Return True if a track label matches Electric Guitar practice tracks."""
    if not label:
        return False
    if EG_INCLUDE_RE.search(label):
        return True
    if include_ag and AG_EXCLUDE_RE.search(label):
        return True
    return False


def infer_extension(label: str, url: str | None, local_path: str | None) -> str:
    """Determine the best file extension for a track."""
    for candidate in (label, local_path or "", urllib.parse.urlparse(url or "").path):
        ext = Path(candidate).suffix.lower()
        if ext in AUDIO_VIDEO_EXTS:
            return ext
    return ".m4a"


def normalize_track_suffix(label: str) -> str:
    """Extract a clean short suffix like EG1, EG2, or Electric_Guitar from a track label."""
    stem = label.strip()
    if Path(stem).suffix.lower() in AUDIO_VIDEO_EXTS:
        stem = Path(stem).stem

    # Strip common PCO prefixes like "Guitar: " or "Guitars - "
    stem = re.sub(r"(?i)^guitars?\s*[:\-]\s*", "", stem).strip()

    # Collapse "EG 1" / "Electric Guitar 2" -> "EG1" / "EG2"
    eg_num = re.fullmatch(r"(?i)(?:eg|e\.?g\.?|electric(?:\s+guitar)?)\s*(\d+)", stem)
    if eg_num:
        return f"EG{eg_num.group(1)}"

    ag_num = re.fullmatch(r"(?i)(?:ag|a\.?g\.?|acoustic(?:\s+guitar)?)\s*(\d*)", stem)
    if ag_num:
        return f"AG{ag_num.group(1)}" if ag_num.group(1) else "AG"

    return sanitize_segment(stem)


def build_dest_path(
    output_dir: Path,
    service_date: str,
    service_name: str,
    order: int,
    song_title: str,
    label: str,
    url: str | None,
    local_path: str | None,
) -> Path:
    """Build <output_dir>/<Date>_<Service>/<NN>_<Song>/<NN>_<Song>_<Track>.<ext>."""
    service_folder = f"{sanitize_segment(service_date)}_{sanitize_segment(service_name)}"
    order_str = f"{order:02d}"
    song_slug = sanitize_segment(song_title)
    song_folder = f"{order_str}_{song_slug}"
    track_suffix = normalize_track_suffix(label)
    ext = infer_extension(label, url, local_path)
    filename = f"{order_str}_{song_slug}_{track_suffix}{ext}"
    return output_dir / service_folder / song_folder / filename


def format_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def extract_plan_id(target: str) -> str | None:
    """Extract numeric Planning Center plan ID from a URL or bare numeric string."""
    stripped = target.strip()
    if stripped.isdigit():
        return stripped
    m = PLAN_ID_RE.search(stripped)
    return m.group(1) if m else None


def launch_context(playwright: Any, profile_dir: Path, *, headless: bool) -> Any:
    """Launch a persistent Chromium context, installing Playwright Chromium if missing."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    try:
        return playwright.chromium.launch_persistent_context(
            str(profile_dir),
            headless=headless,
        )
    except Exception as exc:
        msg = str(exc)
        if "Executable doesn't exist" in msg or "Please run the following command" in msg:
            print("Installing Chromium for Playwright (first-time setup)...", file=sys.stderr)
            subprocess.run(
                [sys.executable, "-m", "playwright", "install", "chromium"],
                check=True,
            )
            return playwright.chromium.launch_persistent_context(
                str(profile_dir),
                headless=headless,
            )
        raise


def fetch_json_via_context(
    context: Any,
    url: str,
    *,
    accept: str = "*/*",
) -> tuple[dict[str, Any] | None, int, str]:
    """GET a Planning Center JSON endpoint using the authenticated browser context."""
    resp = context.request.get(
        url,
        headers={
            "Accept": accept,
            "X-Requested-With": "XMLHttpRequest",
        },
    )
    content_type = (resp.headers.get("content-type") or "").lower()
    if resp.status != 200 or "json" not in content_type:
        return None, resp.status, content_type
    return resp.json(), resp.status, content_type


def fetch_manifest_from_pco(
    plan_id: str,
    *,
    profile_dir: Path,
    headed: bool,
    song_filter: str | None,
    include_ag: bool,
    all_tracks: bool,
) -> dict[str, Any]:
    """Use Playwright (with saved session) to fetch plan metadata, songs, and signed track URLs."""
    from playwright.sync_api import sync_playwright

    plan_url = f"{PCO_ORIGIN}/plans/{plan_id}"
    plan_json_url = f"{PCO_ORIGIN}/plans/{plan_id}.json"

    with sync_playwright() as p:
        context = launch_context(p, profile_dir, headless=not headed)
        try:
            plan_data, status, ctype = fetch_json_via_context(context, plan_json_url)
            if plan_data is None:
                # Session expired or not signed in yet -> reopen visibly for login
                if not headed:
                    context.close()
                    context = launch_context(p, profile_dir, headless=False)

                page = context.pages[0] if context.pages else context.new_page()
                print(
                    f"Opening Planning Center for sign-in ({plan_url})...\n"
                    "Sign in in the browser window; syncing will continue automatically.",
                    file=sys.stderr,
                )
                page.goto(plan_url, wait_until="domcontentloaded")
                page.wait_for_url(
                    re.compile(r"^https://services\.planningcenteronline\.com/"),
                    timeout=300_000,
                )
                plan_data, status, ctype = fetch_json_via_context(context, plan_json_url)
                if plan_data is None:
                    raise RuntimeError(
                        f"Could not fetch {plan_json_url} after sign-in "
                        f"(HTTP {status}, Content-Type: {ctype}). "
                        "Verify you have access to this plan."
                    )

            service_type_id = plan_data["service_type_id"]
            service_name = plan_data.get("plan_title") or plan_data.get("service_type_name") or "Service"
            raw_date = plan_data.get("dates") or plan_data.get("short_dates") or "Unknown_Date"
            service_date = format_service_date(str(raw_date))

            media_url = f"{PCO_ORIGIN}/service_types/{service_type_id}/plans/{plan_id}/media_player"
            media_data, status, ctype = fetch_json_via_context(context, media_url, accept="*/*")
            if media_data is None:
                raise RuntimeError(
                    f"Could not fetch media playlist from {media_url} "
                    f"(HTTP {status}, Content-Type: {ctype})"
                )

            playlist = media_data.get("playlist") or []
            song_items = [item for item in playlist if item.get("key") is not None]
            if not song_items:
                song_items = [item for item in playlist if item.get("tracks")]

            songs_manifest: list[dict[str, Any]] = []
            for order, item in enumerate(song_items, start=1):
                title = str(item.get("title") or f"Song {order}")
                if song_filter and song_filter.lower() not in title.lower():
                    continue

                resolved_tracks: list[dict[str, Any]] = []
                for track in item.get("tracks") or []:
                    label = str(track.get("label") or "")
                    if not (all_tracks or is_electric_guitar_track(label, include_ag=include_ag)):
                        continue

                    signed_url = track.get("src")
                    preview_path = track.get("preview_path")
                    if not signed_url and preview_path:
                        full_preview = urllib.parse.urljoin(PCO_ORIGIN, str(preview_path))
                        preview_json, _, _ = fetch_json_via_context(
                            context,
                            full_preview,
                            accept="application/json, text/javascript, */*; q=0.01",
                        )
                        if preview_json:
                            signed_url = preview_json.get("src")

                    if not signed_url and track.get("download_path"):
                        signed_url = urllib.parse.urljoin(PCO_ORIGIN, str(track["download_path"]))

                    resolved_tracks.append({"label": label, "url": signed_url})

                songs_manifest.append(
                    {
                        "order": order,
                        "title": title,
                        "tracks": resolved_tracks,
                    }
                )

            return {
                "service_date": service_date,
                "service_name": service_name,
                "songs": songs_manifest,
            }
        finally:
            context.close()


def download_or_copy(
    task: TrackTask,
    *,
    force: bool,
    dry_run: bool,
    cookie: str | None,
    timeout: int,
) -> TrackResult:
    if task.dest_path.exists() and task.dest_path.stat().st_size > 0 and not force:
        return TrackResult(
            order=task.order,
            song_title=task.song_title,
            label=task.label,
            status="Skipped (exists)",
            dest_path=task.dest_path,
            size_bytes=task.dest_path.stat().st_size,
        )

    if dry_run:
        return TrackResult(
            order=task.order,
            song_title=task.song_title,
            label=task.label,
            status="Would download" if task.url else "Would copy",
            dest_path=task.dest_path,
        )

    task.dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = task.dest_path.with_suffix(task.dest_path.suffix + ".part")

    try:
        if task.local_path:
            src = Path(task.local_path).expanduser()
            if not src.exists():
                return TrackResult(
                    order=task.order,
                    song_title=task.song_title,
                    label=task.label,
                    status="Error",
                    dest_path=None,
                    detail=f"Local file not found: {src}",
                )
            shutil.copy2(src, tmp_path)
            tmp_path.replace(task.dest_path)
            return TrackResult(
                order=task.order,
                song_title=task.song_title,
                label=task.label,
                status="Copied",
                dest_path=task.dest_path,
                size_bytes=task.dest_path.stat().st_size,
            )

        if not task.url:
            return TrackResult(
                order=task.order,
                song_title=task.song_title,
                label=task.label,
                status="Stream-only / No URL",
                dest_path=None,
            )

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0"
            )
        }
        if cookie:
            headers["Cookie"] = cookie

        req = urllib.request.Request(task.url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with open(tmp_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)

        size = tmp_path.stat().st_size
        if size == 0:
            tmp_path.unlink(missing_ok=True)
            return TrackResult(
                order=task.order,
                song_title=task.song_title,
                label=task.label,
                status="Error",
                dest_path=None,
                detail="Downloaded 0 bytes",
            )

        tmp_path.replace(task.dest_path)
        return TrackResult(
            order=task.order,
            song_title=task.song_title,
            label=task.label,
            status="Downloaded",
            dest_path=task.dest_path,
            size_bytes=size,
        )
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        return TrackResult(
            order=task.order,
            song_title=task.song_title,
            label=task.label,
            status="Error",
            dest_path=None,
            detail=f"HTTP {exc.code}: {exc.reason}",
        )
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return TrackResult(
            order=task.order,
            song_title=task.song_title,
            label=task.label,
            status="Error",
            dest_path=None,
            detail=str(exc),
        )


def print_summary_table(results: list[TrackResult]) -> None:
    headers = ["Order", "Song", "Track", "Status", "Size", "Path / Note"]
    rows = [
        [
            f"{r.order:02d}",
            r.song_title,
            r.label,
            r.status,
            format_size(r.size_bytes),
            str(r.dest_path) if r.dest_path else r.detail,
        ]
        for r in results
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))


def load_manifest_file(source: str) -> dict[str, Any]:
    if source == "-":
        return json.load(sys.stdin)
    with open(Path(source).expanduser(), "r", encoding="utf-8") as f:
        return json.load(f)


def sync_manifest(manifest: dict[str, Any], args: argparse.Namespace) -> int:
    service_date = str(manifest.get("service_date") or "Unknown_Date")
    service_name = str(manifest.get("service_name") or "Service")
    songs = manifest.get("songs") or []

    output_dir = Path(args.output_dir).expanduser().resolve()
    cookie = args.cookie or os.environ.get("PCO_COOKIE")

    tasks: list[TrackTask] = []
    results: list[TrackResult] = []
    seen_dests: dict[Path, int] = {}

    for idx, song in enumerate(songs, start=1):
        order = int(song.get("order") or idx)
        title = str(song.get("title") or f"Song {order}")

        if args.song and args.song.lower() not in title.lower():
            continue

        tracks = song.get("tracks") or []
        matched = [
            t
            for t in tracks
            if args.all_tracks
            or is_electric_guitar_track(str(t.get("label") or ""), include_ag=args.include_ag)
        ]

        if not matched:
            results.append(
                TrackResult(
                    order=order,
                    song_title=title,
                    label="-",
                    status="No EG track",
                    dest_path=None,
                )
            )
            continue

        for track in matched:
            label = str(track.get("label") or "EG")
            url = track.get("url")
            local_path = track.get("local_path")
            dest = build_dest_path(
                output_dir=output_dir,
                service_date=service_date,
                service_name=service_name,
                order=order,
                song_title=title,
                label=label,
                url=url,
                local_path=local_path,
            )
            count = seen_dests.get(dest, 0) + 1
            seen_dests[dest] = count
            if count > 1:
                dest = dest.with_stem(f"{dest.stem}_{count}")

            tasks.append(
                TrackTask(
                    order=order,
                    song_title=title,
                    label=label,
                    url=url,
                    local_path=local_path,
                    dest_path=dest,
                )
            )

    if tasks:
        max_workers = max(1, min(args.workers, len(tasks)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    download_or_copy,
                    task,
                    force=args.force,
                    dry_run=args.dry_run,
                    cookie=cookie,
                    timeout=args.timeout,
                )
                for task in tasks
            ]
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())

    results.sort(key=lambda r: (r.order, r.label.lower()))
    print_summary_table(results)

    errors = [r for r in results if r.status == "Error"]
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pco_eg_sync.py",
        description=(
            "Download and organize Planning Center Electric Guitar practice tracks "
            "from a Planning Center Services plan URL (or a JSON manifest)."
        ),
    )
    parser.add_argument(
        "target",
        help=(
            "Planning Center plan URL (e.g. https://services.planningcenteronline.com/plans/90617152), "
            "numeric plan ID, path to a JSON manifest file, or '-' for stdin."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="Base output directory (default: current working directory).",
    )
    parser.add_argument(
        "--song",
        help="Optional case-insensitive substring filter to sync only matching song(s).",
    )
    parser.add_argument(
        "--include-ag",
        action="store_true",
        help="Also include Acoustic Guitar (AG) tracks.",
    )
    parser.add_argument(
        "--all-tracks",
        action="store_true",
        help="Download all tracks on each song without filtering for Electric Guitar.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files instead of skipping them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned destination paths without downloading files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent downloads (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds per track (default: 60).",
    )
    parser.add_argument(
        "--profile-dir",
        default=str(DEFAULT_PROFILE_DIR),
        help=f"Persistent browser profile directory for saved PCO login (default: {DEFAULT_PROFILE_DIR}).",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Show the browser window even if already signed in.",
    )
    parser.add_argument(
        "--cookie",
        help="Optional Cookie header (or set PCO_COOKIE env var) for manifest mode.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    plan_id = extract_plan_id(args.target)
    if plan_id:
        manifest = fetch_manifest_from_pco(
            plan_id,
            profile_dir=Path(args.profile_dir).expanduser(),
            headed=args.headed,
            song_filter=args.song,
            include_ag=args.include_ag,
            all_tracks=args.all_tracks,
        )
    else:
        manifest = load_manifest_file(args.target)

    return sync_manifest(manifest, args)


if __name__ == "__main__":
    raise SystemExit(main())
