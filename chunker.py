"""Split a video into clip-sized chunks with GPS metadata.

Supports two modes (config.chunk_mode):
- "fixed"  — original 10s fixed-duration chunks
- "smart"  — signal-driven variable-length chunks using GPS speed/heading + frame activity
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
from datetime import timedelta
from typing import Iterator

import cv2
import numpy as np

from config import config
from ingest import GpsTimeline, haversine
from models import FrameMeta, VideoChunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame activity scanner (pass 1)
# ---------------------------------------------------------------------------

def _scan_frame_activity(
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
) -> list[tuple[int, float]]:
    """Read video at a low scan FPS and compute frame-difference scores.

    Returns list of (frame_index, mean_pixel_diff) pairs.
    """
    scan_interval = max(1, int(fps / config.chunk_activity_scan_fps))
    activity: list[tuple[int, float]] = []
    prev_gray = None

    for fi in range(0, total_frames, scan_interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            score = float(np.mean(diff))
            activity.append((fi, score))
        else:
            activity.append((fi, 0.0))

        prev_gray = gray

    logger.info("Activity scan: %d samples at %d-frame intervals", len(activity), scan_interval)
    return activity


def _activity_at_frame(activity: list[tuple[int, float]], frame_idx: int) -> float:
    """Lookup the nearest activity score for a given frame index."""
    if not activity:
        return 0.0
    # Binary search for closest entry
    lo, hi = 0, len(activity) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if activity[mid][0] < frame_idx:
            lo = mid + 1
        else:
            hi = mid
    return activity[lo][1]


def _find_local_min_frame(
    activity: list[tuple[int, float]],
    center_frame: int,
    window_frames: int,
) -> int:
    """Find the frame index with lowest activity score within ±window_frames of center."""
    best_frame = center_frame
    best_score = float("inf")
    for fi, score in activity:
        if abs(fi - center_frame) <= window_frames and score < best_score:
            best_score = score
            best_frame = fi
    return best_frame


# ---------------------------------------------------------------------------
# Boundary finder (pass 2)
# ---------------------------------------------------------------------------

def _find_chunk_boundaries(
    gps: GpsTimeline,
    fps: float,
    total_frames: int,
    activity: list[tuple[int, float]],
) -> list[tuple[int, int, bool]]:
    """Compute variable-length chunk boundaries from GPS + activity signals.

    Returns list of (start_frame, end_frame, is_stationary) tuples.
    """
    min_frames = int(fps * config.chunk_min_sec)
    max_frames = int(fps * config.chunk_max_sec)
    scan_interval = max(1, int(fps / config.chunk_activity_scan_fps))
    window_frames = int(fps * 1.0)  # ±1s for boundary refinement

    boundaries: list[tuple[int, int, bool]] = []
    chunk_start = 0

    while chunk_start < total_frames:
        # Accumulate signals for this candidate chunk
        elapsed = 0
        cumulative_dist = 0.0
        max_heading_delta = 0.0
        all_stationary = True
        max_activity = 0.0
        cut_frame = min(chunk_start + max_frames, total_frames)
        is_stationary = False

        prev_lat, prev_lon = gps.interpolate(
            gps.start_time + timedelta(seconds=chunk_start / fps)
        )

        scan_frame = chunk_start + scan_interval
        while scan_frame < total_frames and scan_frame < chunk_start + max_frames:
            elapsed = scan_frame - chunk_start
            t_now = gps.start_time + timedelta(seconds=scan_frame / fps)

            # GPS signals
            cur_lat, cur_lon = gps.interpolate(t_now)
            step_dist = haversine(prev_lat, prev_lon, cur_lat, cur_lon)
            cumulative_dist += step_dist
            prev_lat, prev_lon = cur_lat, cur_lon

            speed = gps.speed_at(t_now)
            if speed > config.chunk_stationary_speed_ms:
                all_stationary = False

            t_start = gps.start_time + timedelta(seconds=chunk_start / fps)
            heading_d = gps.heading_delta(t_start, t_now)
            max_heading_delta = max(max_heading_delta, heading_d)

            # Frame activity
            act = _activity_at_frame(activity, scan_frame)
            max_activity = max(max_activity, act)

            # Enforce minimum chunk length
            if elapsed < min_frames:
                scan_frame += scan_interval
                continue

            # Cut rules (priority order)

            # 1. Distance-based cut
            if cumulative_dist >= config.chunk_distance_m:
                cut_frame = _find_local_min_frame(activity, scan_frame, window_frames)
                cut_frame = max(cut_frame, chunk_start + min_frames)
                break

            # 2. Turn-based cut
            if max_heading_delta >= config.chunk_heading_threshold_deg:
                cut_frame = _find_local_min_frame(activity, scan_frame, window_frames)
                cut_frame = max(cut_frame, chunk_start + min_frames)
                break

            scan_frame += scan_interval
        else:
            # Reached max_frames or end of video without triggering a cut
            cut_frame = min(chunk_start + max_frames, total_frames)

        # Determine if this chunk is stationary
        is_stationary = all_stationary and max_activity < config.chunk_activity_idle_threshold

        # Ensure cut_frame doesn't exceed total
        cut_frame = min(cut_frame, total_frames)

        if cut_frame > chunk_start:
            boundaries.append((chunk_start, cut_frame, is_stationary))

        chunk_start = cut_frame

    logger.info(
        "Smart boundaries: %d chunks (%d stationary)",
        len(boundaries),
        sum(1 for _, _, s in boundaries if s),
    )
    return boundaries


# ---------------------------------------------------------------------------
# Clip writing helpers
# ---------------------------------------------------------------------------

def _create_writer(temp_path: str, fps: float, w: int, h: int) -> cv2.VideoWriter:
    """Create a VideoWriter with H.264 codec, falling back to mp4v."""
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(temp_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(temp_path, fourcc, fps, (w, h))
    return writer


def _write_chunk_clip(
    cap: cv2.VideoCapture,
    gps: GpsTimeline,
    fps: float,
    start_frame: int,
    end_frame: int,
    sample_count: int,
    video_path: str,
) -> tuple[str, list[FrameMeta]]:
    """Write frames [start_frame, end_frame) to a temp .mp4 and sample frames.

    Returns (temp_clip_path, sampled_frames).
    """
    n_frames = end_frame - start_frame

    # Determine sample indices
    if sample_count > 1:
        sample_indices = [
            start_frame + int(i * (n_frames - 1) / (sample_count - 1))
            for i in range(sample_count)
        ]
    else:
        sample_indices = [start_frame]
    sample_set = set(sample_indices)

    temp_fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(temp_fd)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, first_frame = cap.read()
    if not ret:
        os.remove(temp_path)
        return temp_path, []

    h, w = first_frame.shape[:2]
    writer = _create_writer(temp_path, fps, w, h)
    sampled_frames: list[FrameMeta] = []

    # Write first frame
    writer.write(first_frame)
    if start_frame in sample_set:
        frame_time = gps.start_time + timedelta(seconds=start_frame / fps)
        flat, flon = gps.interpolate(frame_time)
        sampled_frames.append(FrameMeta(
            frame_image=first_frame.copy(),
            timestamp=frame_time,
            gps_lat=flat,
            gps_lon=flon,
            frame_index=start_frame,
            source_path=video_path,
        ))

    # Write remaining frames
    for fi in range(start_frame + 1, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)

        if fi in sample_set:
            frame_time = gps.start_time + timedelta(seconds=fi / fps)
            flat, flon = gps.interpolate(frame_time)
            sampled_frames.append(FrameMeta(
                frame_image=frame.copy(),
                timestamp=frame_time,
                gps_lat=flat,
                gps_lon=flon,
                frame_index=fi,
                source_path=video_path,
            ))

    writer.release()
    return temp_path, sampled_frames


# ---------------------------------------------------------------------------
# Smart chunking (variable-length)
# ---------------------------------------------------------------------------

def _chunk_video_smart(
    cap: cv2.VideoCapture,
    gps: GpsTimeline,
    fps: float,
    total_frames: int,
    video_path: str,
) -> Iterator[VideoChunk]:
    """Smart signal-driven chunking."""
    activity = _scan_frame_activity(cap, fps, total_frames)
    boundaries = _find_chunk_boundaries(gps, fps, total_frames, activity)

    for chunk_index, (start_frame, end_frame, is_stationary) in enumerate(boundaries):
        n_frames = end_frame - start_frame
        chunk_sec = n_frames / fps

        # Variable sample count: more samples for longer chunks
        if is_stationary:
            sample_count = 1
        else:
            sample_count = min(8, max(config.sample_frames_per_chunk, int(chunk_sec / 5)))

        temp_path, sampled_frames = _write_chunk_clip(
            cap, gps, fps, start_frame, end_frame, sample_count, video_path,
        )

        start_elapsed = start_frame / fps
        end_elapsed = (end_frame - 1) / fps
        mid_elapsed = (start_elapsed + end_elapsed) / 2

        start_time = gps.start_time + timedelta(seconds=start_elapsed)
        end_time = gps.start_time + timedelta(seconds=end_elapsed)
        mid_time = gps.start_time + timedelta(seconds=mid_elapsed)
        gps_lat, gps_lon = gps.interpolate(mid_time)

        logger.info(
            "Chunk %d: frames %d-%d (%.1fs), %d sampled, GPS (%.6f, %.6f)%s",
            chunk_index, start_frame, end_frame - 1, chunk_sec,
            len(sampled_frames), gps_lat, gps_lon,
            " [STATIONARY]" if is_stationary else "",
        )

        yield VideoChunk(
            frames=sampled_frames,
            start_time=start_time,
            end_time=end_time,
            gps_lat=gps_lat,
            gps_lon=gps_lon,
            chunk_index=chunk_index,
            temp_clip_path=temp_path,
            is_stationary=is_stationary,
        )


# ---------------------------------------------------------------------------
# Fixed chunking (original 10s logic)
# ---------------------------------------------------------------------------

def _chunk_video_fixed(
    cap: cv2.VideoCapture,
    gps: GpsTimeline,
    fps: float,
    total_frames: int,
    video_path: str,
) -> Iterator[VideoChunk]:
    """Original fixed-duration chunking."""
    chunk_frames = int(fps * config.chunk_duration_sec)
    chunk_index = 0
    frame_index = 0

    while frame_index < total_frames:
        start_frame = frame_index
        end_frame = min(frame_index + chunk_frames, total_frames)

        temp_path, sampled_frames = _write_chunk_clip(
            cap, gps, fps, start_frame, end_frame,
            config.sample_frames_per_chunk, video_path,
        )

        start_elapsed = start_frame / fps
        end_elapsed = (end_frame - 1) / fps
        mid_elapsed = (start_elapsed + end_elapsed) / 2

        start_time = gps.start_time + timedelta(seconds=start_elapsed)
        end_time = gps.start_time + timedelta(seconds=end_elapsed)
        mid_time = gps.start_time + timedelta(seconds=mid_elapsed)
        gps_lat, gps_lon = gps.interpolate(mid_time)

        logger.info(
            "Chunk %d: frames %d-%d, %d sampled, GPS (%.6f, %.6f)",
            chunk_index, start_frame, end_frame - 1,
            len(sampled_frames), gps_lat, gps_lon,
        )

        yield VideoChunk(
            frames=sampled_frames,
            start_time=start_time,
            end_time=end_time,
            gps_lat=gps_lat,
            gps_lon=gps_lon,
            chunk_index=chunk_index,
            temp_clip_path=temp_path,
        )

        frame_index = end_frame
        chunk_index += 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_video(video_path: str, gps_json_path: str) -> Iterator[VideoChunk]:
    """Split a video into chunks with GPS metadata.

    Uses config.chunk_mode to select strategy:
    - "fixed"  — original fixed-duration chunks
    - "smart"  — signal-driven variable-length chunks
    """
    gps = GpsTimeline.from_file(gps_json_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(
        "Chunking %s: %.1f fps, %d total frames, mode=%s",
        video_path, fps, total_frames, config.chunk_mode,
    )

    if config.chunk_mode == "fixed":
        yield from _chunk_video_fixed(cap, gps, fps, total_frames, video_path)
    else:
        yield from _chunk_video_smart(cap, gps, fps, total_frames, video_path)

    cap.release()
    logger.info("Chunking complete")
