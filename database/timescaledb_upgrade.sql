-- ==============================================================================
-- VN Toll Vehicle Counting: PostgreSQL + TimescaleDB Hypertable Upgrade Script
-- ==============================================================================
-- Điều kiện tiên quyết:
--   1. Chạy Alembic migration `alembic -c database/alembic.ini upgrade head`
--      trên PostgreSQL (với biến môi trường DATABASE_URL=postgresql+psycopg://...).
--   2. Các khóa chính tổng hợp (Composite PK) đã được thiết kế khớp 100%:
--      - crossing_events:      PRIMARY KEY (id, crossed_at)
--                              UNIQUE (camera_id, run_id, line_id, track_id, crossed_at)
--      - count_aggregates_5m:  PRIMARY KEY (bucket_start_utc, camera_id, line_id, direction, vehicle_class, run_id)
--      - system_health_logs:   PRIMARY KEY (id, logged_at)
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Chuyển 3 bảng chuỗi thời gian thành Hypertables (chunk 7 ngày)
SELECT create_hypertable(
    'crossing_events',
    by_range('crossed_at', INTERVAL '7 days'),
    if_not_exists => TRUE,
    migrate_data => TRUE
);

SELECT create_hypertable(
    'count_aggregates_5m',
    by_range('bucket_start_utc', INTERVAL '30 days'),
    if_not_exists => TRUE,
    migrate_data => TRUE
);

SELECT create_hypertable(
    'system_health_logs',
    by_range('logged_at', INTERVAL '7 days'),
    if_not_exists => TRUE,
    migrate_data => TRUE
);

-- 2. Chính sách nén dữ liệu cũ (Compression Policy) giúp giảm 80-90% dung lượng ổ đĩa
ALTER TABLE crossing_events SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'camera_id, run_id, line_id',
    timescaledb.compress_orderby = 'crossed_at DESC'
);
SELECT add_compression_policy('crossing_events', INTERVAL '14 days', if_not_exists => TRUE);

ALTER TABLE system_health_logs SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'camera_id, run_id',
    timescaledb.compress_orderby = 'logged_at DESC'
);
SELECT add_compression_policy('system_health_logs', INTERVAL '7 days', if_not_exists => TRUE);

-- 3. Chính sách lưu trữ (Retention Policy) theo chuẩn vận hành trạm thu phí
--    - Log telemetry chi tiết: giữ 30 ngày
--    - Sự kiện từng xe qua vạch: giữ 180 ngày
--    - Bảng tổng hợp 5 phút: giữ 3 năm (1095 ngày)
SELECT add_retention_policy('system_health_logs', INTERVAL '30 days', if_not_exists => TRUE);
SELECT add_retention_policy('crossing_events', INTERVAL '180 days', if_not_exists => TRUE);
SELECT add_retention_policy('count_aggregates_5m', INTERVAL '1095 days', if_not_exists => TRUE);
