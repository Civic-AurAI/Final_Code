"""Cloud Spanner storage for CivicAurAI — V2 hackathon schema with
embeddings, differentiated resolution, and Property Graph."""

from __future__ import annotations

import json
import logging
import math
import uuid

from google.cloud import spanner
from google.cloud.spanner_v1 import param_types

from config import config
from embedder import embed_image, embed_text, embed_video_clip
from models import (
    DEFAULT_ISSUE_CATEGORIES,
    HazardDetection,
    VideoChunk,
    is_auto_resolvable,
    normalize_category,
)

logger = logging.getLogger(__name__)

_client = None
_database = None

# ---------------------------------------------------------------------------
# DDL — V2 hackathon schema (ordered by dependency)
# ---------------------------------------------------------------------------

TABLE_DDL: dict[str, str] = {
    # Phase 1 — reference / taxonomy
    "Districts": """\
CREATE TABLE Districts (
    DistrictId      STRING(50) NOT NULL,
    Name            STRING(MAX) NOT NULL
) PRIMARY KEY (DistrictId)""",

    "IssueCategories": """\
CREATE TABLE IssueCategories (
    CategoryId      STRING(50) NOT NULL,
    DisplayName     STRING(MAX) NOT NULL
) PRIMARY KEY (CategoryId)""",

    # Phase 2 — actors
    "Organizations": """\
CREATE TABLE Organizations (
    OrgId           STRING(36) NOT NULL,
    Name            STRING(MAX) NOT NULL,
    OrgType         STRING(50) NOT NULL,
    Capabilities    ARRAY<STRING(MAX)>
) PRIMARY KEY (OrgId)""",

    "Users": """\
CREATE TABLE Users (
    UserId          STRING(36) NOT NULL,
    Name            STRING(MAX),
    Role            STRING(50) NOT NULL,
    IsAnonymous     BOOL NOT NULL,
    CreatedAt       TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (UserId)""",

    # Phase 3 — edge tables for personalization / routing
    "OrgDistricts": """\
CREATE TABLE OrgDistricts (
    OrgId           STRING(36) NOT NULL,
    DistrictId      STRING(50) NOT NULL
) PRIMARY KEY (OrgId, DistrictId)""",

    "UserDistricts": """\
CREATE TABLE UserDistricts (
    UserId          STRING(36) NOT NULL,
    DistrictId      STRING(50) NOT NULL
) PRIMARY KEY (UserId, DistrictId)""",

    "UserInterests": """\
CREATE TABLE UserInterests (
    UserId          STRING(36) NOT NULL,
    CategoryId      STRING(50) NOT NULL
) PRIMARY KEY (UserId, CategoryId)""",

    # Phase 4 — core entities
    "Issues": """\
CREATE TABLE Issues (
    IssueId         STRING(36) NOT NULL,
    CategoryId      STRING(50) NOT NULL,
    DistrictId      STRING(50),
    Severity        STRING(20),
    Latitude        FLOAT64 NOT NULL,
    Longitude       FLOAT64 NOT NULL,
    Status          STRING(20) NOT NULL,
    CreatedAt       TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true),
    ResolvedAt      TIMESTAMP OPTIONS (allow_commit_timestamp=true),
    AssignedOrgId   STRING(36)
) PRIMARY KEY (IssueId)""",

    "Videos": """\
CREATE TABLE Videos (
    VideoId         STRING(36) NOT NULL,
    SourceDevice    STRING(MAX),
    GcsUri          STRING(MAX) NOT NULL,
    CaptureStartTime TIMESTAMP,
    CaptureEndTime  TIMESTAMP,
    UploadedAt      TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (VideoId)""",

    # Phase 5 — interleaved children
    "IssueEpisodes": """\
CREATE TABLE IssueEpisodes (
    IssueId         STRING(36) NOT NULL,
    EpisodeId       STRING(36) NOT NULL,
    ActorId         STRING(36),
    PreviousStatus  STRING(20),
    NewStatus       STRING(20) NOT NULL,
    Comment         STRING(MAX),
    EpisodeTimestamp TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (IssueId, EpisodeId),
  INTERLEAVE IN PARENT Issues ON DELETE CASCADE""",

    "IssueUpvotes": """\
CREATE TABLE IssueUpvotes (
    IssueId         STRING(36) NOT NULL,
    UserId          STRING(36) NOT NULL,
    UpvotedAt       TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (IssueId, UserId),
  INTERLEAVE IN PARENT Issues ON DELETE CASCADE""",

    "VideoTelemetry": """\
CREATE TABLE VideoTelemetry (
    VideoId         STRING(36) NOT NULL,
    TelemetryTime   TIMESTAMP NOT NULL,
    Latitude        FLOAT64 NOT NULL,
    Longitude       FLOAT64 NOT NULL,
    Heading         FLOAT64,
    Pitch           FLOAT64,
    Roll            FLOAT64
) PRIMARY KEY (VideoId, TelemetryTime),
  INTERLEAVE IN PARENT Videos ON DELETE CASCADE""",

    # Phase 6 — segments, reports, media
    "VideoSegments": """\
CREATE TABLE VideoSegments (
    SegmentId       STRING(36) NOT NULL,
    VideoId         STRING(36) NOT NULL,
    StartTimeOffset FLOAT64 NOT NULL,
    EndTimeOffset   FLOAT64 NOT NULL,
    AiSummary       STRING(MAX),
    GcsUri          STRING(MAX),
    Embedding       ARRAY<FLOAT64>
) PRIMARY KEY (SegmentId)""",

    "Reports": """\
CREATE TABLE Reports (
    ReportId        STRING(36) NOT NULL,
    IssueId         STRING(36) NOT NULL,
    ReporterId      STRING(36),
    SegmentId       STRING(36),
    SourceType      STRING(20) NOT NULL,
    Description     STRING(MAX),
    AiMetadata      JSON,
    ReportedAt      TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true),
    Embedding       ARRAY<FLOAT64>
) PRIMARY KEY (ReportId)""",

    "MediaBlobs": """\
CREATE TABLE MediaBlobs (
    MediaId         STRING(36) NOT NULL,
    ReportId        STRING(36),
    EpisodeId       STRING(36),
    GcsUri          STRING(MAX) NOT NULL,
    MediaType       STRING(20) NOT NULL,
    UploadedAt      TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true),
    Embedding       ARRAY<FLOAT64>
) PRIMARY KEY (MediaId)""",
}

TABLE_ORDER = [
    # Phase 1 — reference
    "Districts", "IssueCategories",
    # Phase 2 — actors
    "Organizations", "Users",
    # Phase 3 — edge tables
    "OrgDistricts", "UserDistricts", "UserInterests",
    # Phase 4 — core
    "Issues", "Videos",
    # Phase 5 — interleaved
    "IssueEpisodes", "IssueUpvotes", "VideoTelemetry",
    # Phase 6 — standalone children
    "VideoSegments", "Reports", "MediaBlobs",
]

GRAPH_DDL = """\
CREATE PROPERTY GRAPH CivicGraph
    NODE TABLES (
        Users, Organizations, Issues, Videos, VideoSegments,
        Reports, MediaBlobs, Districts, IssueCategories
    )
    EDGE TABLES (
        Issues AS AssignedTo
            DESTINATION KEY (AssignedOrgId) REFERENCES Organizations
            LABEL ASSIGNED_TO,
        Issues AS LocatedIn
            DESTINATION KEY (DistrictId) REFERENCES Districts
            LABEL LOCATED_IN,
        Issues AS HasCategory
            DESTINATION KEY (CategoryId) REFERENCES IssueCategories
            LABEL HAS_CATEGORY,
        Reports AS RelatesToIssue
            DESTINATION KEY (IssueId) REFERENCES Issues
            LABEL RELATES_TO,
        Reports AS SubmittedBy
            DESTINATION KEY (ReporterId) REFERENCES Users
            LABEL SUBMITTED_BY,
        Reports AS IdentifiedIn
            DESTINATION KEY (SegmentId) REFERENCES VideoSegments
            LABEL IDENTIFIED_IN,
        IssueUpvotes AS Upvoted
            SOURCE KEY (UserId) REFERENCES Users
            DESTINATION KEY (IssueId) REFERENCES Issues
            LABEL UPVOTED,
        VideoSegments AS SegmentOf
            DESTINATION KEY (VideoId) REFERENCES Videos
            LABEL EXTRACTED_FROM,
        OrgDistricts AS OperatesIn
            SOURCE KEY (OrgId) REFERENCES Organizations
            DESTINATION KEY (DistrictId) REFERENCES Districts
            LABEL OPERATES_IN,
        UserDistricts AS LivesIn
            SOURCE KEY (UserId) REFERENCES Users
            DESTINATION KEY (DistrictId) REFERENCES Districts
            LABEL LIVES_IN,
        UserInterests AS InterestedIn
            SOURCE KEY (UserId) REFERENCES Users
            DESTINATION KEY (CategoryId) REFERENCES IssueCategories
            LABEL INTERESTED_IN
    )"""

# Tables from V1 schema that should be dropped if present
LEGACY_TABLES = [
    "video_chunks", "known_hazards",
    # V1 tables that changed structure
    "IssueDistricts",
]


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------

def get_database():
    global _client, _database
    if _database is None:
        _client = spanner.Client(project=config.gcp_project_id)
        instance = _client.instance(config.spanner_instance_id)
        _database = instance.database(config.spanner_database_id)
    return _database


def _existing_tables() -> set[str]:
    db = get_database()
    with db.snapshot() as snapshot:
        results = snapshot.execute_sql(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = ''"
        )
        return {row[0] for row in results}


def _graph_exists(graph_name: str = "CivicGraph") -> bool:
    db = get_database()
    try:
        with db.snapshot() as snapshot:
            results = snapshot.execute_sql(
                "SELECT property_graph_name FROM information_schema.property_graphs "
                "WHERE property_graph_name = @name",
                params={"name": graph_name},
                param_types={"name": param_types.STRING},
            )
            return bool(list(results))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Schema management
# ---------------------------------------------------------------------------

def ensure_tables() -> None:
    """Create all CivicAurAI V2 tables + property graph. Drop legacy tables."""
    existing = _existing_tables()

    # Drop legacy tables
    drop_ddl = []
    for legacy in LEGACY_TABLES:
        if legacy in existing:
            drop_ddl.append(f"DROP TABLE {legacy}")
    if drop_ddl:
        db = get_database()
        op = db.update_ddl(drop_ddl)
        op.result()
        logger.info("Dropped legacy tables: %s", [t for t in LEGACY_TABLES if t in existing])
        existing = _existing_tables()

    # Create missing tables in dependency order
    create_ddl = []
    for name in TABLE_ORDER:
        if name not in existing:
            create_ddl.append(TABLE_DDL[name])

    if create_ddl:
        db = get_database()
        op = db.update_ddl(create_ddl)
        op.result()
        logger.info("Created %d Spanner tables", len(create_ddl))
    else:
        logger.info("All Spanner tables already exist")

    # Create property graph if missing (requires Enterprise edition)
    if not _graph_exists():
        try:
            db = get_database()
            op = db.update_ddl([GRAPH_DDL])
            op.result()
            logger.info("Created CivicGraph property graph")
        except Exception as e:
            if "ENTERPRISE" in str(e) or "GRAPH" in str(e):
                logger.warning(
                    "Skipping CivicGraph creation — requires Spanner Enterprise edition. "
                    "All relational tables are functional without it."
                )
            else:
                raise


# ---------------------------------------------------------------------------
# Seed data — SF hackathon
# ---------------------------------------------------------------------------

def ensure_seed_data() -> None:
    """Seed Districts, Categories, Orgs, Users, and edges (idempotent)."""
    db = get_database()

    # --- IssueCategories ---
    with db.snapshot() as snapshot:
        results = snapshot.execute_sql("SELECT CategoryId FROM IssueCategories")
        existing_cats = {row[0] for row in results}

    missing_cats = [c for c in DEFAULT_ISSUE_CATEGORIES if c.category_id not in existing_cats]
    if missing_cats:
        with db.batch() as batch:
            batch.insert(
                "IssueCategories",
                columns=["CategoryId", "DisplayName"],
                values=[[c.category_id, c.display_name] for c in missing_cats],
            )
        logger.info("Seeded %d issue categories", len(missing_cats))

    # --- Districts ---
    _seed_if_missing(db, "Districts", "DistrictId", [
        {"DistrictId": "dist-tenderloin", "Name": "Tenderloin"},
        {"DistrictId": "dist-mission", "Name": "Mission District"},
        {"DistrictId": "dist-embarcadero", "Name": "Embarcadero / Pier 39"},
        {"DistrictId": "dist-soma", "Name": "SOMA"},
    ])

    # --- Organizations ---
    _seed_if_missing(db, "Organizations", "OrgId", [
        {"OrgId": "org-dpw-09", "Name": "DPW / RECOLOGY", "OrgType": "CITY_AGENCY",
         "Capabilities": ["GARBAGE", "HEAVY_LIFTING", "BIOHAZARD", "ANIMAL_WASTE"]},
        {"OrgId": "org-hot-soma", "Name": "Homeless Outreach Team (HOT-SOMA)", "OrgType": "COMMUNITY_GROUP",
         "Capabilities": ["SOCIAL_SERVICES", "MEDICAL_RESPONSE", "SHELTER_ROUTING"]},
        {"OrgId": "org-tenderloin-care", "Name": "Tenderloin Care Providers", "OrgType": "COMMUNITY_GROUP",
         "Capabilities": ["NEEDLE_CLEANUP", "SOCIAL_SERVICES", "PERSON_IN_DISTRESS"]},
        {"OrgId": "org-mission-food", "Name": "Mission Food & Housing Network", "OrgType": "COMMUNITY_GROUP",
         "Capabilities": ["FOOD_DISTRIBUTION", "NECESSITY_PACKS"]},
        {"OrgId": "org-muni-fix", "Name": "SF-MUNI-FIX", "OrgType": "CITY_AGENCY",
         "Capabilities": ["ELECTRICAL", "ROAD_REPAIR", "SIGNAL_MAINTENANCE"]},
        {"OrgId": "org-pier-maint", "Name": "Port of SF Maintenance", "OrgType": "CITY_AGENCY",
         "Capabilities": ["PIER_CLEANUP", "TOURIST_AREA_MAINTENANCE"]},
    ])

    # --- Users ---
    _seed_users_if_missing(db, [
        {"UserId": "user-ai-vision", "Name": "CivicGuardian Vision System", "Role": "AI_SYSTEM", "IsAnonymous": False},
        {"UserId": "user-anon-guest", "Name": "Guest User", "Role": "CITIZEN", "IsAnonymous": True},
        {"UserId": "user-dev-adit", "Name": "Adit", "Role": "PARTNER", "IsAnonymous": False},
        {"UserId": "user-dev-csaba", "Name": "Csaba", "Role": "PARTNER", "IsAnonymous": False},
        {"UserId": "user-dev-chili", "Name": "Chili", "Role": "PARTNER", "IsAnonymous": False},
        {"UserId": "user-dev-pryanka", "Name": "Pryanka", "Role": "PARTNER", "IsAnonymous": False},
    ])

    # --- Edge tables ---
    _seed_edges(db, "OrgDistricts", ["OrgId", "DistrictId"], [
        ["org-tenderloin-care", "dist-tenderloin"],
        ["org-mission-food", "dist-mission"],
        ["org-hot-soma", "dist-soma"],
        ["org-hot-soma", "dist-tenderloin"],
        ["org-pier-maint", "dist-embarcadero"],
    ])

    _seed_edges(db, "UserDistricts", ["UserId", "DistrictId"], [
        ["user-dev-csaba", "dist-mission"],
        ["user-dev-pryanka", "dist-tenderloin"],
    ])

    _seed_edges(db, "UserInterests", ["UserId", "CategoryId"], [
        ["user-dev-adit", "HOMELESS_OUTREACH"],
        ["user-dev-chili", "BIOHAZARD"],
    ])


def _seed_if_missing(db, table: str, pk_col: str, rows: list[dict]) -> None:
    """Insert rows if their PK doesn't already exist."""
    with db.snapshot() as snapshot:
        results = snapshot.execute_sql(f"SELECT {pk_col} FROM {table}")
        existing = {row[0] for row in results}

    missing = [r for r in rows if r[pk_col] not in existing]
    if not missing:
        return

    columns = list(missing[0].keys())
    with db.batch() as batch:
        batch.insert(table, columns=columns, values=[[r[c] for c in columns] for r in missing])
    logger.info("Seeded %d rows into %s", len(missing), table)


def _seed_users_if_missing(db, users: list[dict]) -> None:
    """Insert users with CreatedAt timestamp."""
    with db.snapshot() as snapshot:
        results = snapshot.execute_sql("SELECT UserId FROM Users")
        existing = {row[0] for row in results}

    missing = [u for u in users if u["UserId"] not in existing]
    if not missing:
        return

    with db.batch() as batch:
        batch.insert(
            "Users",
            columns=["UserId", "Name", "Role", "IsAnonymous", "CreatedAt"],
            values=[[u["UserId"], u["Name"], u["Role"], u["IsAnonymous"],
                     spanner.COMMIT_TIMESTAMP] for u in missing],
        )
    logger.info("Seeded %d users", len(missing))


def _seed_edges(db, table: str, columns: list[str], rows: list[list]) -> None:
    """Insert edge rows if they don't exist (best-effort, ignores dupes)."""
    try:
        with db.batch() as batch:
            batch.insert(table, columns=columns, values=rows)
    except Exception:
        pass  # Ignore duplicate key errors on edges


# ---------------------------------------------------------------------------
# Haversine helper + Issue dedup
# ---------------------------------------------------------------------------

def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in metres between two GPS points (haversine formula)."""
    R = 6_371_000  # Earth radius in metres
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bbox(lat: float, lon: float, radius_m: float):
    """Return (min_lat, max_lat, min_lon, max_lon) bounding box."""
    d_lat = radius_m / 111_320.0
    d_lon = radius_m / (111_320.0 * math.cos(math.radians(lat)))
    return lat - d_lat, lat + d_lat, lon - d_lon, lon + d_lon


def _find_nearby_issue(category_id: str, gps_lat: float, gps_lon: float) -> str | None:
    """Find an unresolved Issue of the same category within dedup_radius_meters.
    Uses bounding-box pre-filter + haversine for exact distance.
    Returns IssueId if found, else None."""
    if not config.dedup_enabled:
        return None

    db = get_database()
    radius = config.dedup_radius_meters
    min_lat, max_lat, min_lon, max_lon = _bbox(gps_lat, gps_lon, radius)

    with db.snapshot() as snapshot:
        results = snapshot.execute_sql(
            "SELECT IssueId, Latitude, Longitude FROM Issues "
            "WHERE CategoryId = @cat "
            "AND Status NOT IN ('RESOLVED', 'VERIFIED') "
            "AND Latitude BETWEEN @min_lat AND @max_lat "
            "AND Longitude BETWEEN @min_lon AND @max_lon",
            params={
                "cat": category_id,
                "min_lat": min_lat, "max_lat": max_lat,
                "min_lon": min_lon, "max_lon": max_lon,
            },
            param_types={
                "cat": param_types.STRING,
                "min_lat": param_types.FLOAT64, "max_lat": param_types.FLOAT64,
                "min_lon": param_types.FLOAT64, "max_lon": param_types.FLOAT64,
            },
        )
        for row in results:
            if _haversine_m(gps_lat, gps_lon, row[1], row[2]) <= radius:
                return row[0]

    return None


# ---------------------------------------------------------------------------
# Issue + Episode helpers
# ---------------------------------------------------------------------------

def _create_issue(
    category_id: str,
    description: str,
    lat: float,
    lon: float,
    severity: str,
) -> str:
    """Create a new Issue + initial episode. Returns issue_id."""
    issue_id = str(uuid.uuid4())
    episode_id = str(uuid.uuid4())
    db = get_database()

    with db.batch() as batch:
        batch.insert(
            "Issues",
            columns=["IssueId", "CategoryId", "Severity", "Latitude", "Longitude",
                      "Status", "CreatedAt"],
            values=[[issue_id, category_id, severity, lat, lon,
                     "NEW", spanner.COMMIT_TIMESTAMP]],
        )
        batch.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, config.ai_system_user_id, None,
                "NEW", description, spanner.COMMIT_TIMESTAMP,
            ]],
        )

    logger.info("Created new issue %s (%s)", issue_id, category_id)
    return issue_id


def _add_sighting_episode(issue_id: str, description: str) -> None:
    """Append a sighting episode to an existing Issue (keeps current status)."""
    episode_id = str(uuid.uuid4())
    db = get_database()

    # Need to read current status first
    with db.snapshot() as snapshot:
        results = snapshot.execute_sql(
            "SELECT Status FROM Issues WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        rows = list(results)
        current_status = rows[0][0] if rows else "NEW"

    with db.batch() as batch:
        batch.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, config.ai_system_user_id,
                current_status, current_status,
                f"Sighting: {description}", spanner.COMMIT_TIMESTAMP,
            ]],
        )

    logger.info("Added sighting episode to issue %s", issue_id)


# ---------------------------------------------------------------------------
# Report + MediaBlob helpers
# ---------------------------------------------------------------------------

def _create_report(
    issue_id: str,
    description: str,
    confidence: float,
    segment_id: str | None,
    source_type: str = "AI_VISION",
    reporter_id: str | None = None,
) -> str:
    """Create a report linked to an Issue. Returns report_id."""
    report_id = str(uuid.uuid4())
    db = get_database()

    ai_metadata = json.dumps({"confidence": confidence})
    text_embedding = embed_text(description)

    with db.batch() as batch:
        batch.insert(
            "Reports",
            columns=[
                "ReportId", "IssueId", "ReporterId", "SegmentId",
                "SourceType", "Description", "AiMetadata", "ReportedAt", "Embedding",
            ],
            values=[[
                report_id, issue_id, reporter_id or config.ai_system_user_id,
                segment_id, source_type, description, ai_metadata,
                spanner.COMMIT_TIMESTAMP, text_embedding,
            ]],
        )

    return report_id


def _create_media_blob(
    report_id: str,
    media_type: str,
    gcs_uri: str,
) -> str:
    """Create a MediaBlob linked to a Report. Returns media_id."""
    media_id = str(uuid.uuid4())
    db = get_database()

    if media_type == "PHOTO":
        clip_embedding = embed_image(gcs_uri)
    else:
        clip_embedding = embed_video_clip(gcs_uri)

    with db.batch() as batch:
        batch.insert(
            "MediaBlobs",
            columns=["MediaId", "ReportId", "GcsUri", "MediaType", "UploadedAt", "Embedding"],
            values=[[media_id, report_id, gcs_uri, media_type,
                     spanner.COMMIT_TIMESTAMP, clip_embedding]],
        )

    return media_id


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def insert_video(video_name: str) -> str:
    """Create a Videos row for the input file. Returns video_id."""
    video_id = str(uuid.uuid4())
    db = get_database()

    with db.batch() as batch:
        batch.insert(
            "Videos",
            columns=["VideoId", "SourceDevice", "GcsUri", "UploadedAt"],
            values=[[video_id, video_name, f"gs://local/{video_name}",
                     spanner.COMMIT_TIMESTAMP]],
        )

    logger.info("Created video record %s for %s", video_id, video_name)
    return video_id


def insert_segment(video_id: str, chunk: VideoChunk, gcs_url: str) -> str:
    """Create a VideoSegments row. Returns segment_id."""
    segment_id = str(uuid.uuid4())
    db = get_database()

    # Compute time offsets in seconds from chunk start/end times
    start_offset = 0.0
    end_offset = (chunk.end_time - chunk.start_time).total_seconds()

    clip_embedding = embed_video_clip(gcs_url)

    with db.batch() as batch:
        batch.insert(
            "VideoSegments",
            columns=[
                "SegmentId", "VideoId", "StartTimeOffset", "EndTimeOffset",
                "GcsUri", "Embedding",
            ],
            values=[[
                segment_id, video_id, start_offset, end_offset,
                gcs_url, clip_embedding,
            ]],
        )

    logger.info("Stored segment %s (chunk %d)", segment_id, chunk.chunk_index)
    return segment_id


def insert_detection(
    video_id: str | None,
    segment_id: str | None,
    clip_gcs_url: str,
    detection: HazardDetection,
    gps_lat: float,
    gps_lon: float,
    source_type: str = "AI_VISION",
    reporter_id: str | None = None,
    media_type: str = "VIDEO_CLIP",
) -> None:
    """Process a hazard detection: dedup → Issue → Report → MediaBlob."""
    category_id = normalize_category(detection.hazard_type)

    # Dedup: find existing Issue nearby with same category
    existing_issue_id = _find_nearby_issue(category_id, gps_lat, gps_lon)

    if existing_issue_id:
        issue_id = existing_issue_id
        _add_sighting_episode(issue_id, detection.description)
    else:
        issue_id = _create_issue(
            category_id=category_id,
            description=detection.description,
            lat=gps_lat,
            lon=gps_lon,
            severity=detection.severity,
        )

    # Create Report linked to Issue
    report_id = _create_report(
        issue_id=issue_id,
        description=detection.description,
        confidence=detection.confidence,
        segment_id=segment_id,
        source_type=source_type,
        reporter_id=reporter_id,
    )

    # Create MediaBlob linking the media
    _create_media_blob(report_id, media_type, clip_gcs_url)

    logger.info(
        "Detection stored: issue=%s, report=%s, category=%s, source=%s",
        issue_id, report_id, category_id, source_type,
    )


# ---------------------------------------------------------------------------
# Resolution detection — differentiated by category
# ---------------------------------------------------------------------------

def _resolve_issue(issue_id: str, previous_status: str = "NEW") -> None:
    """Mark an Issue as RESOLVED and log a STATUS_CHANGE episode."""
    episode_id = str(uuid.uuid4())
    db = get_database()

    def _txn(transaction):
        transaction.execute_update(
            "UPDATE Issues SET Status = 'RESOLVED', "
            "ResolvedAt = PENDING_COMMIT_TIMESTAMP() "
            "WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        transaction.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, config.ai_system_user_id,
                previous_status, "RESOLVED",
                "Auto-resolved: hazard not detected on follow-up pass",
                spanner.COMMIT_TIMESTAMP,
            ]],
        )

    db.run_in_transaction(_txn)
    logger.info("Auto-resolved issue %s", issue_id)


def _verify_issue(issue_id: str) -> None:
    """Mark a RESOLVED issue as VERIFIED by camera confirmation."""
    episode_id = str(uuid.uuid4())
    db = get_database()

    def _txn(transaction):
        transaction.execute_update(
            "UPDATE Issues SET Status = 'VERIFIED' "
            "WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        transaction.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, config.ai_system_user_id,
                "RESOLVED", "VERIFIED",
                "Follow-up camera pass confirmed resolution",
                spanner.COMMIT_TIMESTAMP,
            ]],
        )

    db.run_in_transaction(_txn)
    logger.info("Verified issue %s", issue_id)


def check_nearby_resolutions(
    gps_lat: float,
    gps_lon: float,
    detected_categories: set[str],
) -> None:
    """Check active/resolved Issues near this location.

    - Active issues (NEW/IN_PROGRESS) whose category NOT detected:
        - Transient → auto-resolve
        - Infrastructure → skip (needs manual resolution)
    - RESOLVED issues whose category NOT detected → verify
    """
    if not config.resolution_enabled:
        return

    db = get_database()
    radius = config.resolution_scan_radius_meters
    min_lat, max_lat, min_lon, max_lon = _bbox(gps_lat, gps_lon, radius)

    with db.snapshot() as snapshot:
        results = snapshot.execute_sql(
            "SELECT IssueId, CategoryId, Status, Latitude, Longitude FROM Issues "
            "WHERE Status IN ('NEW', 'IN_PROGRESS', 'RESOLVED') "
            "AND Latitude BETWEEN @min_lat AND @max_lat "
            "AND Longitude BETWEEN @min_lon AND @max_lon",
            params={
                "min_lat": min_lat, "max_lat": max_lat,
                "min_lon": min_lon, "max_lon": max_lon,
            },
            param_types={
                "min_lat": param_types.FLOAT64, "max_lat": param_types.FLOAT64,
                "min_lon": param_types.FLOAT64, "max_lon": param_types.FLOAT64,
            },
        )
        # Filter by exact haversine distance
        nearby_issues = [
            (row[0], row[1], row[2])
            for row in results
            if _haversine_m(gps_lat, gps_lon, row[3], row[4]) <= radius
        ]

    for issue_id, category_id, status in nearby_issues:
        if category_id in detected_categories:
            # Issue confirmed present — no action needed
            continue

        # Category NOT detected near this location
        if status == "RESOLVED":
            # Already resolved → verify it
            _verify_issue(issue_id)
        elif is_auto_resolvable(category_id):
            # Transient issue → auto-resolve
            _resolve_issue(issue_id, previous_status=status)
        else:
            # Infrastructure issue → skip, needs manual resolution
            logger.info(
                "Issue %s (%s) is infrastructure — skipping auto-resolve",
                issue_id, category_id,
            )


# ---------------------------------------------------------------------------
# Civic authority functions (for future API use)
# ---------------------------------------------------------------------------

def assign_issue_to_org(issue_id: str, org_id: str, actor_id: str | None = None) -> None:
    """Assign an infrastructure issue to an organization."""
    episode_id = str(uuid.uuid4())
    db = get_database()

    def _txn(transaction):
        # Read current status
        result = transaction.execute_sql(
            "SELECT Status FROM Issues WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        rows = list(result)
        prev_status = rows[0][0] if rows else "NEW"

        transaction.execute_update(
            "UPDATE Issues SET Status = 'IN_PROGRESS', AssignedOrgId = @org "
            "WHERE IssueId = @iid",
            params={"iid": issue_id, "org": org_id},
            param_types={"iid": param_types.STRING, "org": param_types.STRING},
        )
        transaction.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, actor_id, prev_status, "IN_PROGRESS",
                f"Assigned to organization {org_id}",
                spanner.COMMIT_TIMESTAMP,
            ]],
        )

    db.run_in_transaction(_txn)
    logger.info("Assigned issue %s to org %s", issue_id, org_id)


def resolve_issue_manually(issue_id: str, actor_id: str, notes: str = "") -> None:
    """Civic authority marks an issue as RESOLVED."""
    episode_id = str(uuid.uuid4())
    db = get_database()

    def _txn(transaction):
        result = transaction.execute_sql(
            "SELECT Status FROM Issues WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        rows = list(result)
        prev_status = rows[0][0] if rows else "IN_PROGRESS"

        transaction.execute_update(
            "UPDATE Issues SET Status = 'RESOLVED', "
            "ResolvedAt = PENDING_COMMIT_TIMESTAMP() "
            "WHERE IssueId = @iid",
            params={"iid": issue_id},
            param_types={"iid": param_types.STRING},
        )
        transaction.insert(
            "IssueEpisodes",
            columns=["IssueId", "EpisodeId", "ActorId", "PreviousStatus",
                      "NewStatus", "Comment", "EpisodeTimestamp"],
            values=[[
                issue_id, episode_id, actor_id, prev_status, "RESOLVED",
                notes or "Manually resolved by civic authority",
                spanner.COMMIT_TIMESTAMP,
            ]],
        )

    db.run_in_transaction(_txn)
    logger.info("Manually resolved issue %s by %s", issue_id, actor_id)
