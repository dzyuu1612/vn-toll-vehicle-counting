"""Initial VN Toll 7-table schema with TimescaleDB-ready composite primary keys.

Revision ID: 0001_initial_vn_toll
Revises:
Create Date: 2026-12-07 09:00:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial_vn_toll"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. stations
    op.create_table(
        "stations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("station_code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("location", sa.String(length=256), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("station_code"),
    )

    # 2. cameras
    op.create_table(
        "cameras",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("station_id", sa.String(length=36), nullable=False),
        sa.Column("camera_code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("stream_uri", sa.String(length=512), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("fps_nominal", sa.Float(), nullable=False),
        sa.Column("frame_width", sa.Integer(), nullable=False),
        sa.Column("frame_height", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["station_id"], ["stations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("camera_code"),
    )
    op.create_index("ix_cameras_station_id", "cameras", ["station_id"], unique=False)

    # 3. counting_lines
    op.create_table(
        "counting_lines",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=False),
        sa.Column("line_code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("direction_name", sa.String(length=64), nullable=False),
        sa.Column("outbound_direction_name", sa.String(length=64), nullable=False),
        sa.Column("bidirectional", sa.Boolean(), nullable=False),
        sa.Column("entry_line_json", sa.JSON(), nullable=False),
        sa.Column("exit_line_json", sa.JSON(), nullable=False),
        sa.Column("ref_width", sa.Integer(), nullable=False),
        sa.Column("ref_height", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("camera_id", "line_code", name="uq_counting_lines_camera_line"),
    )
    op.create_index("ix_counting_lines_camera_id", "counting_lines", ["camera_id"], unique=False)

    # 4. model_runs
    op.create_table(
        "model_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=False),
        sa.Column("line_id", sa.String(length=36), nullable=True),
        sa.Column("model_key", sa.String(length=32), nullable=False),
        sa.Column("variant", sa.String(length=32), nullable=False),
        sa.Column("weights_path", sa.String(length=512), nullable=True),
        sa.Column("coco_to_vn6", sa.Boolean(), nullable=False),
        sa.Column("conf_threshold", sa.Float(), nullable=False),
        sa.Column("video_path", sa.String(length=512), nullable=True),
        sa.Column("max_frames", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=True),
        sa.Column("total_frames", sa.Integer(), nullable=False),
        sa.Column("processed_frames", sa.Integer(), nullable=False),
        sa.Column("avg_detector_fps", sa.Float(), nullable=False),
        sa.Column("avg_e2e_fps", sa.Float(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["line_id"], ["counting_lines.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_runs_camera_id", "model_runs", ["camera_id"], unique=False)
    op.create_index("ix_model_runs_model_key", "model_runs", ["model_key"], unique=False)
    op.create_index("ix_model_runs_status", "model_runs", ["status"], unique=False)

    # 5. crossing_events (Composite PK (id, crossed_at) + Idempotency Unique Constraint)
    op.create_table(
        "crossing_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("crossed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("line_id", sa.String(length=64), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=False),
        sa.Column("vehicle_class", sa.String(length=32), nullable=False),
        sa.Column("direction", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("frame_idx", sa.Integer(), nullable=False),
        sa.Column("pts_ms", sa.Float(), nullable=False),
        sa.Column("anchor_x", sa.Float(), nullable=False),
        sa.Column("anchor_y", sa.Float(), nullable=False),
        sa.Column("dwell_ms", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", "crossed_at"),
        sa.UniqueConstraint(
            "camera_id",
            "run_id",
            "line_id",
            "track_id",
            "crossed_at",
            name="uq_crossing_events_idempotency",
        ),
    )
    op.create_index("ix_crossing_events_camera_id", "crossing_events", ["camera_id"], unique=False)
    op.create_index("ix_crossing_events_run_id", "crossing_events", ["run_id"], unique=False)
    op.create_index("ix_crossing_events_line_id", "crossing_events", ["line_id"], unique=False)
    op.create_index(
        "ix_crossing_events_vehicle_class", "crossing_events", ["vehicle_class"], unique=False
    )
    op.create_index("ix_crossing_events_direction", "crossing_events", ["direction"], unique=False)
    op.create_index(
        "ix_crossing_events_camera_crossed_at",
        "crossing_events",
        ["camera_id", "crossed_at"],
        unique=False,
    )
    op.create_index(
        "ix_crossing_events_run_crossed_at",
        "crossing_events",
        ["run_id", "crossed_at"],
        unique=False,
    )

    # 6. count_aggregates_5m
    op.create_table(
        "count_aggregates_5m",
        sa.Column("bucket_start_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=False),
        sa.Column("line_id", sa.String(length=64), nullable=False),
        sa.Column("direction", sa.String(length=64), nullable=False),
        sa.Column("vehicle_class", sa.String(length=32), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("vehicle_count", sa.Integer(), nullable=False),
        sa.Column("avg_confidence", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint(
            "bucket_start_utc",
            "camera_id",
            "line_id",
            "direction",
            "vehicle_class",
            "run_id",
        ),
    )
    op.create_index(
        "ix_count_aggregates_5m_cam_bucket",
        "count_aggregates_5m",
        ["camera_id", "bucket_start_utc"],
        unique=False,
    )

    # 7. system_health_logs (Composite PK (id, logged_at))
    op.create_table(
        "system_health_logs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("logged_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=True),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("fps_detector", sa.Float(), nullable=False),
        sa.Column("fps_e2e", sa.Float(), nullable=False),
        sa.Column("gpu_mem_mb", sa.Float(), nullable=False),
        sa.Column("dropped_frames", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("message", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["model_runs.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", "logged_at"),
    )
    op.create_index(
        "ix_system_health_logs_camera_id", "system_health_logs", ["camera_id"], unique=False
    )
    op.create_index("ix_system_health_logs_run_id", "system_health_logs", ["run_id"], unique=False)
    op.create_index(
        "ix_system_health_logs_cam_logged",
        "system_health_logs",
        ["camera_id", "logged_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("system_health_logs")
    op.drop_table("count_aggregates_5m")
    op.drop_table("crossing_events")
    op.drop_table("model_runs")
    op.drop_table("counting_lines")
    op.drop_table("cameras")
    op.drop_table("stations")
