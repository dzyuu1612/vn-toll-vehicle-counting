export type ModelKey = "rf_detr" | "d_fine" | "rt_detr_v2" | "yolo26";

export type InferenceBackend = "auto" | "pytorch" | "onnxruntime" | "openvino";

export type Point2D = [number, number];

export interface ModelCatalogItem {
  key: ModelKey;
  display_name: string;
  family: string;
  license: string;
  commercial_safe: boolean;
  variants: string[];
}

export interface ActiveWorkerInfo {
  run_id: string;
  camera_id: string;
  pid: number;
  log_path: string;
}

export type UserRole = "admin" | "operator" | "auditor";

export interface AuthUserRead {
  username: string;
  role: UserRole;
  auth_enabled: boolean;
  auth_method?: string;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: AuthUserRead;
}

export interface HealthCheckResponse {
  status: string;
  db_dialect: string;
  sqlite_journal_mode: string | null;
  cuda_available: boolean;
  gpu_name: string | null;
  gpu_total_vram_mb: number | null;
  auth_enabled?: boolean;
  privacy_blur_enabled?: boolean;
  model_catalog: ModelCatalogItem[];
  active_workers: ActiveWorkerInfo[];
}

export interface StationRead {
  id: string;
  station_code: string;
  name: string;
  location: string | null;
  description: string | null;
  created_at: string;
}

export interface CameraCreatePayload {
  station_id: string;
  camera_code: string;
  name: string;
  stream_uri: string;
  source_type?: string;
  fps_nominal?: number;
  frame_width?: number;
  frame_height?: number;
  is_active?: boolean;
}

export interface CameraRead {
  id: string;
  station_id: string;
  camera_code: string;
  name: string;
  stream_uri: string;
  source_type: string;
  fps_nominal: number;
  frame_width: number;
  frame_height: number;
  is_active: boolean;
  created_at: string;
}

export interface CountingLineUpsertPayload {
  line_code?: string;
  name?: string | null;
  direction_name?: string | null;
  outbound_direction_name?: string | null;
  bidirectional?: boolean | null;
  entry_line: [Point2D, Point2D];
  exit_line: [Point2D, Point2D];
  ref_width: number;
  ref_height: number;
  is_active?: boolean;
}

export interface CountingLineRead {
  id: string;
  camera_id: string;
  line_code: string;
  name: string;
  direction_name: string;
  outbound_direction_name: string;
  bidirectional: boolean;
  entry_line: [Point2D, Point2D];
  exit_line: [Point2D, Point2D];
  ref_width: number;
  ref_height: number;
  is_active: boolean;
  updated_at: string;
}

export interface UploadVideoResponse {
  filename: string;
  saved_path: string;
  size_bytes: number;
  content_type: string;
}

export interface JobStartPayload {
  camera_id: string;
  model_key: ModelKey;
  variant: string;
  inference_backend?: InferenceBackend;
  weights_path?: string | null;
  coco_to_vn6?: boolean;
  conf_threshold?: number;
  video_path?: string | null;
  max_frames?: number | null;
  line_id?: string | null;
}

export interface ModelRunRead {
  id: string;
  camera_id: string;
  line_id: string | null;
  model_key: string;
  variant: string;
  inference_backend?: InferenceBackend | string;
  weights_path: string | null;
  coco_to_vn6: boolean;
  conf_threshold: number;
  video_path: string | null;
  max_frames: number | null;
  status: string;
  pid: number | null;
  total_frames: number;
  processed_frames: number;
  avg_detector_fps: number;
  avg_e2e_fps: number;
  error_message: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
}

export interface RegisteredWeightRead {
  model_key: ModelKey;
  display_name: string;
  license: string;
  commercial_safe: boolean;
  recipe_id: string;
  epochs: number;
  val_f1: number;
  val_precision?: number | null;
  val_recall?: number | null;
  golden_map50: number | null;
  cpu_best_fps?: number | null;
  gpu_fps?: number | null;
  best_conf: number;
  weights_path: string;
  coco_to_vn6: boolean;
  available: boolean;
}

export interface AnalyticsSummaryResponse {
  camera_id: string | null;
  run_id: string | null;
  total_count: number;
  counts_by_direction: Record<string, number>;
  counts_by_class: Record<string, number>;
  counts_by_direction_and_class: Record<string, Record<string, number>>;
  avg_confidence: number;
}

export interface Timeseries5mRow {
  bucket_start_utc: string;
  camera_id: string;
  line_id: string;
  direction: string;
  vehicle_class: string;
  run_id: string;
  vehicle_count: number;
  avg_confidence: number;
}

export interface CrossingEventRead {
  id: string;
  crossed_at: string;
  camera_id: string;
  run_id: string;
  line_id: string;
  track_id: number;
  class_id: number;
  vehicle_class: string;
  direction: string;
  confidence: number;
  frame_idx: number;
  pts_ms: number;
  anchor_x: number;
  anchor_y: number;
  dwell_ms: number;
  snapshot_path?: string | null;
  snapshot_url?: string | null;
  ocr_tag?: string | null;
}

export interface PaginatedEventsResponse {
  total: number;
  limit: number;
  offset: number;
  items: CrossingEventRead[];
}

export interface SystemHealthLogRead {
  id: string;
  logged_at: string;
  camera_id: string | null;
  run_id: string | null;
  fps_detector: number;
  fps_e2e: number;
  gpu_mem_mb: number;
  dropped_frames: number;
  status: string;
  message: string | null;
}

export interface LiveWsActiveRun {
  run_id: string;
  model_key: string;
  variant: string;
  inference_backend?: InferenceBackend | string;
  status: string;
  processed_frames: number;
  total_frames: number;
  avg_detector_fps: number;
  avg_e2e_fps: number;
}

export interface LiveWsRecentEvent {
  id: string;
  crossed_at: string;
  track_id: number;
  vehicle_class: string;
  direction: string;
  confidence: number;
  frame_idx: number;
  snapshot_path?: string | null;
  snapshot_url?: string | null;
  ocr_tag?: string | null;
}

export interface LiveWsHealth {
  logged_at: string;
  fps_detector: number;
  fps_e2e: number;
  gpu_mem_mb: number;
  dropped_frames: number;
  status: string;
  message?: string | null;
}

export interface LiveWsMessage {
  camera_id: string;
  camera_code: string;
  camera_active: boolean;
  timestamp_utc: string;
  active_run: LiveWsActiveRun | null;
  total_count: number;
  counts_by_direction: Record<string, number>;
  counts_by_class: Record<string, number>;
  recent_events: LiveWsRecentEvent[];
  latest_health: LiveWsHealth | null;
  error?: string;
}

export type WsConnectionStatus = "connecting" | "connected" | "reconnecting" | "closed";

// Phase 4 Surveillance Alerts & Evidence Retention
export interface AlertRuleUpdate {
  enabled?: boolean | null;
  popup_enabled?: boolean | null;
  sound_enabled?: boolean | null;
  filter_classes?: string[] | null;
  filter_directions?: string[] | null;
  telegram_enabled?: boolean | null;
  telegram_bot_token?: string | null;
  clear_telegram_token?: boolean;
  telegram_chat_id?: string | null;
  webhook_enabled?: boolean | null;
  webhook_url?: string | null;
  snapshot_retention_days?: number | null;
  cooldown_s?: number | null;
}

export interface AlertRuleRead {
  id: string | null;
  camera_id: string | null;
  enabled: boolean;
  popup_enabled: boolean;
  sound_enabled: boolean;
  filter_classes: string[];
  filter_directions: string[];
  telegram_enabled: boolean;
  telegram_token_masked: string | null;
  telegram_token_configured: boolean;
  telegram_chat_id: string | null;
  webhook_enabled: boolean;
  webhook_url: string | null;
  snapshot_retention_days: number;
  cooldown_s: number;
  updated_at: string | null;
}

export interface AlertChannelTestResult {
  sent: boolean;
  detail: string;
}

export interface AlertTestResponse {
  camera_id: string | null;
  telegram: AlertChannelTestResult;
  webhook: AlertChannelTestResult;
}

export interface PruneSnapshotsResponse {
  retention_days: number;
  deleted_files: number;
  freed_bytes: number;
}

// Step 5 Training Summary
export interface Step5LeaderboardItem {
  model_key: string;
  display_name: string;
  license: string;
  commercial_safe: boolean;
  recipe_id: string;
  num_runs: number;
  mean_best_f1: number;
  std_best_f1: number;
  mean_best_conf: number;
  mean_precision: number;
  mean_recall: number;
  mean_train_time_s: number;
  mean_peak_vram_mb: number;
}

export interface Step5BenchmarkResponse {
  generated_at_utc: string;
  total_runs_scanned: number;
  analyzed_runs: number;
  models_covered: string[];
  recipes_covered: string[];
  hardware_profiles_covered: string[];
  best_commercial_apache2: Step5LeaderboardItem | null;
  best_overall_including_ref: Step5LeaderboardItem | null;
  aggregated_leaderboard: Step5LeaderboardItem[];
}

// Step 6 Benchmark Results
export interface Step6RuntimeInfo {
  model_key: string;
  display_name: string;
  family: string;
  variant: string;
  imgsz: number;
  license: string;
  commercial_safe: boolean;
  params_m: number | null;
  onnx_export_status: string;
  onnx_path: string | null;
  onnx_size_mb: number | null;
  gpu_pytorch?: {
    status: string;
    device_name?: string;
    mean_ms?: number;
    p50_ms?: number;
    p95_ms?: number;
    fps?: number;
    peak_vram_mb?: number;
  };
  gpu_fps: number | null;
  gpu_mean_ms: number | null;
  gpu_p95_ms: number | null;
  peak_vram_mb: number | null;
  cpu_ort_mean_ms: number | null;
  cpu_ort_p50_ms: number | null;
  cpu_ort_p95_ms: number | null;
  cpu_ort_fps: number | null;
  cpu_openvino_mean_ms: number | null;
  cpu_openvino_p50_ms: number | null;
  cpu_openvino_p95_ms: number | null;
  cpu_openvino_fps: number | null;
  cpu_openvino_precision_hint?: string | null;
  cpu_intra_op_threads?: number | null;
  tensorrt_probe?: string | null;
  e2e_detector_fps?: number | null;
  e2e_pipeline_fps?: number | null;
}

export interface Step6ModelEntry {
  model_key: string;
  display_name: string;
  family: string;
  license: string;
  commercial_safe: boolean;
  tier_a_detection: {
    operating_conf: number;
    iou_threshold: number;
    num_images: number;
    num_gt_annotations: number;
    num_predictions: number;
    map_50_95: number;
    map_50: number;
    map_75: number;
    ap_small: number;
    ap_medium: number;
    ap_large: number;
    precision: number;
    recall: number;
    f1: number;
    macro_f1: number;
  };
  tier_b_mot: {
    iou_threshold: number;
    num_clips: number;
    total_gt: number;
    total_pred: number;
    idsw: number;
    fragmentations: number;
    mota: number;
    motp: number;
    idf1: number;
    hota: number;
    deta: number;
    assa: number;
  };
  tier_c_counting: {
    num_rows: number;
    total_gt_volume: number;
    total_pred_volume: number;
    mae: number;
    rmse: number;
    wape: number;
    smape: number;
    counting_accuracy_pct: number;
    bias: number;
    directional_confusion_pct: number;
  };
  runtime: Step6RuntimeInfo;
}

export interface Step6ScorecardItem {
  model_key: string;
  display_name: string;
  license: string;
  commercial_safe: boolean;
  map_50: number;
  f1: number;
  hota: number;
  counting_accuracy_pct: number;
  gpu_fps: number;
  cpu_best_fps: number;
  accuracy_score_100: number;
  counting_score_100: number;
  speed_score_100: number;
  license_score_100: number;
  weighted_accuracy: number;
  weighted_counting: number;
  weighted_speed: number;
  weighted_license: number;
  total_score: number;
  recommendation_tier: string;
  rank: number;
}

export interface Step6BenchmarkResponse {
  generated_at_utc: string;
  evaluation_mode: string;
  weights_mode: string;
  variant: string;
  imgsz: number;
  operating_conf: number;
  models: Step6ModelEntry[];
  scorecard: Step6ScorecardItem[];
}

export const VN6_LABELS: Record<string, string> = {
  motorbike: "Xe máy",
  bicycle: "Xe đạp",
  car: "Ô tô con",
  bus: "Xe buýt/Khách",
  truck: "Xe tải",
  container_trailer: "Container",
};

export const VN6_ORDER: readonly string[] = [
  "motorbike",
  "bicycle",
  "car",
  "bus",
  "truck",
  "container_trailer",
];

export const RECIPE_LABELS: Record<string, string> = {
  recipe_a_baseline_balanced: "Cách 1: Baseline Cân Bằng",
  recipe_b_small_obj_vn_dense: "Cách 2: Vật Thể Nhỏ & Mật Độ VN",
  recipe_c_fast_regularized_edge: "Cách 3: Edge Nhanh & Điều Chuẩn",
};
