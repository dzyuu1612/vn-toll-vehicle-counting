import { useCallback, useEffect, useState } from "react";
import {
  HardDrives,
  ShieldCheck,
  Plus,
  ArrowsClockwise,
  Pulse,
  Cpu,
  VideoCamera,
  LockKey,
  EyeSlash,
} from "@phosphor-icons/react";
import {
  createCamera,
  fetchHealthLogs,
  fetchJobs,
  fetchStations,
} from "../api/client";
import type {
  CameraRead,
  HealthCheckResponse,
  ModelRunRead,
  StationRead,
  SystemHealthLogRead,
  UserRole,
} from "../types/api";
import {
  EmptyState,
  InlineErrorBanner,
  LicenseBadge,
  RunStatusBadge,
  SectionHeader,
  SkeletonPanel,
  formatNum,
  formatUtcShort,
} from "./StatusUi";

interface SystemHealthViewProps {
  health: HealthCheckResponse | null;
  cameras: CameraRead[];
  onReloadSystem: () => Promise<void> | void;
  userRole?: UserRole;
}

export function SystemHealthView({
  health,
  cameras,
  onReloadSystem,
  userRole,
}: SystemHealthViewProps) {
  const canManageCameras = !health?.auth_enabled || userRole === "admin";
  const authEnabled = Boolean(health?.auth_enabled);
  const privacyBlurEnabled = Boolean(health?.privacy_blur_enabled);
  const [stations, setStations] = useState<StationRead[]>([]);
  const [jobs, setJobs] = useState<ModelRunRead[]>([]);
  const [logs, setLogs] = useState<SystemHealthLogRead[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Add Camera Form
  const [showAddForm, setShowAddForm] = useState(false);
  const [stationId, setStationId] = useState("");
  const [cameraCode, setCameraCode] = useState("");
  const [cameraName, setCameraName] = useState("");
  const [streamUri, setStreamUri] = useState("data/raw/sample_videos/vehicles.mp4");
  const [sourceType, setSourceType] = useState("video_file");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const loadDetails = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [stList, jobList, logList] = await Promise.all([
        fetchStations(),
        fetchJobs(undefined, 25),
        fetchHealthLogs(30),
      ]);
      setStations(stList);
      if (stList.length > 0) {
        setStationId((prev) => prev || stList[0].id);
      }
      setJobs(jobList);
      setLogs(logList);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Không thể tải danh sách Worker Jobs và System Health Logs.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDetails();
  }, [loadDetails]);

  const handleRefreshAll = async () => {
    await Promise.all([onReloadSystem(), loadDetails()]);
  };

  const handleCreateCamera = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canManageCameras) {
      setCreateError("Chỉ tài khoản Admin mới có quyền đăng ký camera mới.");
      return;
    }
    if (!stationId) {
      setCreateError("Chưa có trạm thu phí (station_id) hợp lệ.");
      return;
    }
    setCreating(true);
    setCreateError(null);
    try {
      await createCamera({
        station_id: stationId,
        camera_code: cameraCode.trim(),
        name: cameraName.trim(),
        stream_uri: streamUri.trim(),
        source_type: sourceType,
        fps_nominal: 25,
        frame_width: 1280,
        frame_height: 720,
        is_active: true,
      });
      setCameraCode("");
      setCameraName("");
      setShowAddForm(false);
      await handleRefreshAll();
    } catch (err) {
      setCreateError(
        err instanceof Error ? err.message : "Không thể đăng ký camera mới.",
      );
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#EAE9E4] bg-white">
        <SectionHeader
          title="Giám Sát Phần Cứng, Cơ Sở Dữ Liệu WAL & Worker Telemetry"
          subtitle="Theo dõi GPU CUDA VRAM, chế độ SQLite WAL, danh mục camera bảo mật RTSP và tiến trình Worker độc lập."
          actions={
            <button
              type="button"
              onClick={handleRefreshAll}
              className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#EAE9E4] bg-white px-3 py-1.5 text-xs font-semibold text-[#18181B] hover:border-[#0E0F11] active:translate-y-[1px]"
            >
              <ArrowsClockwise size={14} weight="bold" />
              Làm mới trạng thái
            </button>
          }
        />
        <div className="flex flex-wrap items-center gap-2 border-t border-[#EAE9E4] bg-[#F7F6F2]/60 px-5 py-2.5">
          <span className="text-[11px] font-semibold text-[#6B6A65] uppercase">
            Trạng thái bảo mật:
          </span>
          <span
            className={`font-mono-telemetry inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-0.5 text-[11px] font-semibold ${
              authEnabled
                ? "border-[#0F766E] bg-[#EDF7F2] text-[#0F766E]"
                : "border-[#C2410C] bg-[#FEF6E7] text-[#C2410C]"
            }`}
          >
            <LockKey size={13} weight="bold" />
            {authEnabled ? "Xác thực RBAC: BẬT" : "Xác thực RBAC: TẮT (DEV)"}
          </span>
          <span
            className={`font-mono-telemetry inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-0.5 text-[11px] font-semibold ${
              privacyBlurEnabled
                ? "border-[#0F766E] bg-[#EDF7F2] text-[#0F766E]"
                : "border-[#EAE9E4] bg-white text-[#6B6A65]"
            }`}
          >
            <EyeSlash size={13} weight="bold" />
            {privacyBlurEnabled ? "Làm mờ riêng tư: BẬT" : "Làm mờ riêng tư: TẮT"}
          </span>
        </div>
      </div>

      {error ? <InlineErrorBanner message={error} onRetry={handleRefreshAll} /> : null}

      {/* 4 System Health Cards */}
      <div className="grid grid-cols-1 gap-px rounded-lg border border-[#EAE9E4] bg-[#EAE9E4] sm:grid-cols-2 lg:grid-cols-4">
        <div className="bg-white p-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#6B6A65] uppercase">
              GPU & CUDA VRAM
            </span>
            <Cpu size={16} weight="bold" className="text-[#D92B2B]" />
          </div>
          <p className="mt-1.5 text-sm font-semibold leading-snug break-words text-[#18181B]">
            {health?.gpu_name ?? (health?.cuda_available ? "CUDA Active" : "CPU Fallback")}
          </p>
          <p className="font-mono-telemetry mt-1 text-xs text-[#6B6A65]">
            {health?.gpu_total_vram_mb
              ? `${health.gpu_total_vram_mb.toFixed(0)} MB Total VRAM`
              : "Không phát hiện CUDA GPU"}
          </p>
        </div>

        <div className="bg-white p-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#6B6A65] uppercase">
              Database & WAL Mode
            </span>
            <HardDrives size={16} weight="bold" className="text-[#0F6B50]" />
          </div>
          <p className="font-mono-telemetry mt-1.5 text-sm font-bold text-[#18181B] uppercase">
            {health?.db_dialect ?? "--"} ·{" "}
            {(health?.sqlite_journal_mode ?? "n/a").toUpperCase()}
          </p>
          <p className="mt-1 text-xs text-[#0F6B50]">
            Concurrent Read/Write Isolated
          </p>
        </div>

        <div className="bg-white p-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#6B6A65] uppercase">
              Active Workers
            </span>
            <Pulse size={16} weight="bold" className="text-[#D92B2B]" />
          </div>
          <p className="font-mono-telemetry mt-1.5 text-2xl font-bold text-[#18181B]">
            {health?.active_workers.length ?? 0}
          </p>
          <p className="font-mono-telemetry mt-0.5 truncate text-[11px] text-[#6B6A65]">
            {health && health.active_workers.length > 0
              ? health.active_workers.map((w) => `PID:${w.pid}`).join(", ")
              : "Không có worker đang chạy"}
          </p>
        </div>

        <div className="bg-white p-4">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#6B6A65] uppercase">
              Model Catalog
            </span>
            <ShieldCheck size={16} weight="bold" className="text-[#0F6B50]" />
          </div>
          <p className="font-mono-telemetry mt-1.5 text-2xl font-bold text-[#18181B]">
            {health?.model_catalog.length ?? 0} Models
          </p>
          <p className="mt-0.5 text-xs text-[#6B6A65]">
            3 Apache-2.0 + 1 AGPL-3.0 Ref
          </p>
        </div>
      </div>

      {/* Model Catalog Quick Strip */}
      {health?.model_catalog && health.model_catalog.length > 0 ? (
        <div className="rounded-lg border border-[#EAE9E4] bg-white">
          <div className="border-b border-[#EAE9E4] px-4 py-2.5">
            <h2 className="text-xs font-bold text-[#18181B] uppercase">
              Danh Mục 4 Mô Hình Đã Nạp (configs/models_4way.yaml)
            </h2>
          </div>
          <div className="grid grid-cols-1 gap-px bg-[#EAE9E4] sm:grid-cols-2 lg:grid-cols-4">
            {health.model_catalog.map((m) => (
              <div key={m.key} className="bg-white p-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-bold text-[#18181B]">
                    {m.display_name}
                  </span>
                  <LicenseBadge
                    license={m.license}
                    commercialSafe={m.commercial_safe}
                  />
                </div>
                <p className="font-mono-telemetry mt-1 text-[11px] text-[#6B6A65]">
                  {m.family} · Variants: {m.variants.join(", ")}
                </p>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Camera Registry + Inline Add Camera Form */}
      <div className="rounded-lg border border-[#EAE9E4] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#EAE9E4] px-4 py-3">
          <div className="flex items-center gap-2">
            <VideoCamera size={16} weight="bold" className="text-[#18181B]" />
            <div>
              <h2 className="text-xs font-bold text-[#18181B] uppercase">
                Danh Sách Camera & Bảo Mật Nguồn Stream
              </h2>
              <p className="text-[11px] text-[#6B6A65]">
                Mọi thông tin đăng nhập RTSP/HTTP (user:password) đều được tự động che thành *** bởi tầng Pydantic CameraRead trước khi trả về UI.
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={!canManageCameras}
            title={
              !canManageCameras
                ? "Chỉ tài khoản Admin mới có quyền thêm Camera khi bật xác thực RBAC."
                : undefined
            }
            onClick={() => {
              if (!canManageCameras) return;
              setShowAddForm((v) => !v);
              setCreateError(null);
            }}
            className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#18181B] bg-[#18181B] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#B91C1C] disabled:cursor-not-allowed disabled:opacity-50 active:translate-y-[1px]"
          >
            <Plus size={14} weight="bold" />
            {showAddForm ? "Đóng form" : "Thêm Camera"}
          </button>
        </div>

        {!canManageCameras ? (
          <div className="border-b border-[#EAE9E4] bg-[#FEF6E7] px-4 py-2 text-xs font-medium text-[#C2410C]">
            Quyền hạn chế: chỉ vai trò admin mới có thể đăng ký Camera hoặc thay đổi cấu hình trạm khi RBAC đang BẬT.
          </div>
        ) : null}

        {showAddForm && canManageCameras ? (
          <form
            onSubmit={handleCreateCamera}
            className="border-b border-[#EAE9E4] bg-[#F7F6F2]/70 p-4"
          >
            {createError ? (
              <div className="mb-3">
                <InlineErrorBanner message={createError} />
              </div>
            ) : null}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <div>
                <label
                  htmlFor="add-cam-station"
                  className="mb-1 block text-xs font-semibold text-[#18181B]"
                >
                  Trạm thu phí
                </label>
                <select
                  id="add-cam-station"
                  value={stationId}
                  onChange={(e) => setStationId(e.target.value)}
                  className="w-full rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-2 text-xs text-[#18181B]"
                >
                  {stations.map((st) => (
                    <option key={st.id} value={st.id}>
                      {st.station_code} · {st.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="add-cam-code"
                  className="mb-1 block text-xs font-semibold text-[#18181B]"
                >
                  Mã Camera (camera_code)
                </label>
                <input
                  id="add-cam-code"
                  type="text"
                  required
                  value={cameraCode}
                  onChange={(e) => setCameraCode(e.target.value)}
                  placeholder="cam_lane_02"
                  className="font-mono-telemetry w-full rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-2 text-xs text-[#18181B]"
                />
              </div>

              <div>
                <label
                  htmlFor="add-cam-name"
                  className="mb-1 block text-xs font-semibold text-[#18181B]"
                >
                  Tên Camera
                </label>
                <input
                  id="add-cam-name"
                  type="text"
                  required
                  value={cameraName}
                  onChange={(e) => setCameraName(e.target.value)}
                  placeholder="Làn 02 - Xe tải"
                  className="w-full rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-2 text-xs text-[#18181B]"
                />
              </div>

              <div>
                <label
                  htmlFor="add-cam-uri"
                  className="mb-1 block text-xs font-semibold text-[#18181B]"
                >
                  Stream URI / Video Path
                </label>
                <input
                  id="add-cam-uri"
                  type="text"
                  required
                  value={streamUri}
                  onChange={(e) => setStreamUri(e.target.value)}
                  placeholder="data/raw/... hoặc rtsp://user:pass@ip:554/stream"
                  className="font-mono-telemetry w-full rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-2 text-xs text-[#18181B]"
                />
                <p className="font-mono-telemetry mt-1 text-[10px] text-[#6B6A65]">
                  Hỗ trợ: data/raw/..., rtsp://, rtmp://, http://
                </p>
              </div>

              <div className="flex items-end gap-2">
                <div className="flex-1">
                  <label
                    htmlFor="add-cam-type"
                    className="mb-1 block text-xs font-semibold text-[#18181B]"
                  >
                    Loại nguồn
                  </label>
                  <select
                    id="add-cam-type"
                    value={sourceType}
                    onChange={(e) => setSourceType(e.target.value)}
                    className="w-full rounded-lg border border-[#EAE9E4] bg-white px-2 py-2 text-xs text-[#18181B]"
                  >
                    <option value="video_file">video_file</option>
                    <option value="rtsp">rtsp</option>
                    <option value="rtmp">rtmp</option>
                    <option value="http">http</option>
                  </select>
                </div>
                <button
                  type="submit"
                  disabled={creating}
                  className="cursor-pointer whitespace-nowrap rounded-lg border border-[#0E0F11] bg-[#0E0F11] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#272A30] disabled:opacity-60 active:translate-y-[1px]"
                >
                  {creating ? "Lưu..." : "Lưu Camera"}
                </button>
              </div>
            </div>
          </form>
        ) : null}

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#EAE9E4] bg-[#F7F6F2] text-[11px] font-semibold text-[#6B6A65] uppercase">
                <th className="px-3 py-2.5">Mã Camera</th>
                <th className="px-3 py-2.5">Tên hiển thị</th>
                <th className="px-3 py-2.5">Loại</th>
                <th className="px-3 py-2.5">Stream URI (Đã che mật khẩu RTSP)</th>
                <th className="px-3 py-2.5 text-right">Độ phân giải / FPS</th>
                <th className="px-3 py-2.5">Trạng thái</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F0EC]">
              {cameras.map((cam) => (
                <tr key={cam.id} className="hover:bg-[#F7F6F2]/60">
                  <td className="font-mono-telemetry px-3 py-2.5 font-bold text-[#18181B]">
                    {cam.camera_code}
                  </td>
                  <td className="px-3 py-2.5 font-medium text-[#18181B]">
                    {cam.name}
                  </td>
                  <td className="font-mono-telemetry px-3 py-2.5 text-[#6B6A65]">
                    {cam.source_type}
                  </td>
                  <td className="font-mono-telemetry px-3 py-2.5 text-[#18181B]">
                    {cam.stream_uri}
                  </td>
                  <td className="font-mono-telemetry px-3 py-2.5 text-right text-[#6B6A65]">
                    {cam.frame_width}x{cam.frame_height} @ {cam.fps_nominal}fps
                  </td>
                  <td className="px-3 py-2.5">
                    <span
                      className={`font-mono-telemetry inline-flex rounded-lg border px-2 py-0.5 text-[10px] font-semibold uppercase ${
                        cam.is_active
                          ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                          : "border-[#EAE9E4] bg-[#F7F6F2] text-[#6B6A65]"
                      }`}
                    >
                      {cam.is_active ? "ACTIVE" : "INACTIVE"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <SkeletonPanel lines={6} />
          <SkeletonPanel lines={6} />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Recent Worker Jobs */}
          <div className="rounded-lg border border-[#EAE9E4] bg-white">
            <div className="border-b border-[#EAE9E4] px-4 py-3">
              <h2 className="text-xs font-bold text-[#18181B] uppercase">
                Lịch Sử Worker Jobs (ModelRun)
              </h2>
            </div>
            {jobs.length === 0 ? (
              <div className="p-5">
                <EmptyState
                  title="Chưa có Worker Job nào"
                  description="Khởi chạy suy luận AI ở tab Giám Sát & Vạch 2 Cổng để ghi nhận ModelRun."
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#EAE9E4] bg-[#F7F6F2] text-[11px] font-semibold text-[#6B6A65] uppercase">
                      <th className="px-3 py-2">Run ID</th>
                      <th className="px-3 py-2">Mô hình</th>
                      <th className="px-3 py-2">Trạng thái</th>
                      <th className="px-3 py-2 text-right">Frames</th>
                      <th className="px-3 py-2 text-right">detFPS / e2eFPS</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F1F0EC]">
                    {jobs.map((job) => (
                      <tr key={job.id} className="hover:bg-[#F7F6F2]/60">
                        <td className="font-mono-telemetry px-3 py-2 text-[#6B6A65]">
                          {job.id.slice(0, 8)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 font-semibold text-[#18181B]">
                          <div>{job.model_key}/{job.variant}</div>
                          {job.inference_backend ? (
                            <span className="mt-0.5 inline-block rounded border border-[#EAE9E4] bg-[#FBFBF9] px-1.5 py-0.5 text-[10px] font-medium text-[#6B6A65]">
                              {job.inference_backend}
                            </span>
                          ) : null}
                        </td>
                        <td className="px-3 py-2">
                          <RunStatusBadge status={job.status} />
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {job.processed_frames}/{job.total_frames}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {formatNum(job.avg_detector_fps, 1)} /{" "}
                          {formatNum(job.avg_e2e_fps, 1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* SystemHealthLog Telemetry Feed */}
          <div className="rounded-lg border border-[#EAE9E4] bg-white">
            <div className="border-b border-[#EAE9E4] px-4 py-3">
              <h2 className="text-xs font-bold text-[#18181B] uppercase">
                SystemHealthLog Telemetry Feed
              </h2>
            </div>
            {logs.length === 0 ? (
              <div className="p-5">
                <EmptyState
                  title="Chưa có log telemetry"
                  description="SystemHealthLog sẽ tự động cập nhật khi Inference Worker chạy."
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#EAE9E4] bg-[#F7F6F2] text-[11px] font-semibold text-[#6B6A65] uppercase">
                      <th className="px-3 py-2">Thời gian</th>
                      <th className="px-3 py-2">Trạng thái</th>
                      <th className="px-3 py-2 text-right">detFPS</th>
                      <th className="px-3 py-2 text-right">e2eFPS</th>
                      <th className="px-3 py-2 text-right">VRAM (MB)</th>
                      <th className="px-3 py-2 text-right">Drop</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F1F0EC]">
                    {logs.map((log) => (
                      <tr key={log.id} className="hover:bg-[#F7F6F2]/60">
                        <td className="font-mono-telemetry px-3 py-2 text-[#6B6A65]">
                          {formatUtcShort(log.logged_at)}
                        </td>
                        <td className="px-3 py-2">
                          <RunStatusBadge status={log.status} />
                          {log.message ? (
                            <p
                              title={log.message}
                              className="mt-0.5 max-w-[180px] truncate text-[10px] text-[#6B6A65]"
                            >
                              {log.message}
                            </p>
                          ) : null}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {formatNum(log.fps_detector, 1)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {formatNum(log.fps_e2e, 1)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {formatNum(log.gpu_mem_mb, 0)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right">
                          {log.dropped_frames}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
