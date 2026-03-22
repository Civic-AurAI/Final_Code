"""Citizen photo pipeline — analyzes a single image for hazards,
uploads to GCS, stores results in Spanner (CivicAurAI schema)."""

from __future__ import annotations

import logging
import os
import sys
import uuid
from datetime import datetime, timezone

import cv2

from analyzer import analyze_frames
from config import config
from models import FrameMeta, normalize_category
from spanner_store import (
    check_nearby_resolutions,
    ensure_seed_data,
    ensure_tables,
    insert_detection,
)
from storage import upload_photo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run(image_path: str, gps_lat: float, gps_lon: float) -> None:
    """Run the hazard detection pipeline on a single photo."""
    ensure_tables()
    ensure_seed_data()

    image_name = os.path.basename(image_path)
    logger.info("Starting photo pipeline for %s", image_name)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        logger.error("Failed to load image: %s", image_path)
        return

    # Upload photo to GCS
    photo_id = str(uuid.uuid4())
    gcs_url = upload_photo(image_path, photo_id)

    # Wrap as a single FrameMeta and analyze
    frame = FrameMeta(
        frame_image=img,
        timestamp=datetime.now(timezone.utc),
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        frame_index=0,
        source_path=image_path,
    )

    logger.info("Analyzing photo (%dx%d) at GPS (%.6f, %.6f)",
                img.shape[1], img.shape[0], gps_lat, gps_lon)
    detections = analyze_frames([frame])
    hazards = [d for d in detections if d.confidence >= config.confidence_threshold]

    detected_categories: set[str] = set()

    if hazards:
        for det in hazards:
            insert_detection(
                video_id=None,
                segment_id=None,
                clip_gcs_url=gcs_url,
                detection=det,
                gps_lat=gps_lat,
                gps_lon=gps_lon,
                source_type="CITIZEN_APP",
                media_type="PHOTO",
            )
            detected_categories.add(normalize_category(det.hazard_type))
            logger.info(
                "HAZARD: %s — %s (confidence=%.2f, severity=%s) → %s",
                det.hazard_type, det.description,
                det.confidence, det.severity, gcs_url,
            )
    else:
        logger.info("No hazards detected in photo")

    # Resolution check — same as video pipeline
    check_nearby_resolutions(gps_lat, gps_lon, detected_categories)

    logger.info("Photo pipeline finished for %s", image_name)


def main() -> None:
    """Entry point.

    Usage: python image_service.py <image.jpg> <latitude> <longitude>
    """
    if len(sys.argv) < 4:
        print("Usage: python image_service.py <image.jpg> <latitude> <longitude>")
        sys.exit(1)

    image_path = sys.argv[1]
    gps_lat = float(sys.argv[2])
    gps_lon = float(sys.argv[3])

    run(image_path, gps_lat, gps_lon)


if __name__ == "__main__":
    main()
