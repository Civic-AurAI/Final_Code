from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # GCP
    gcp_project_id: str = ""
    gcp_region: str = "us-central1"

    # Gemini Vision (Vertex AI)
    gemini_model: str = "gemini-2.5-flash"

    # Chunking
    chunk_mode: str = "smart"  # "smart" | "fixed"
    chunk_duration_sec: float = 10.0  # fixed mode only
    sample_frames_per_chunk: int = 4
    chunk_min_sec: float = 5.0
    chunk_max_sec: float = 30.0
    chunk_distance_m: float = 50.0
    chunk_heading_threshold_deg: float = 45.0
    chunk_stationary_speed_ms: float = 0.5
    chunk_activity_scan_fps: float = 2.0
    chunk_activity_idle_threshold: float = 3.0
    chunk_skip_stationary_analysis: bool = True

    # Cloud Storage
    gcs_bucket_name: str = ""
    gcs_clips_prefix: str = "clips/"

    # Spanner
    spanner_instance_id: str = ""
    spanner_database_id: str = ""

    # Detection
    confidence_threshold: float = 0.7

    # Deduplication (GPS + hazard type)
    dedup_radius_meters: float = 20.0
    dedup_enabled: bool = True

    # Resolution detection
    resolution_enabled: bool = True
    resolution_miss_threshold: int = 1  # consecutive passes without detection → resolve
    resolution_scan_radius_meters: float = 30.0  # scan radius for nearby active issues

    # Embeddings (Vertex AI)
    embeddings_enabled: bool = True
    text_embedding_model: str = "text-embedding-005"
    multimodal_embedding_model: str = "multimodalembedding@001"

    # AI System user ID (for ActorId in episodes)
    ai_system_user_id: str = "user-ai-vision"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


config = Settings()
