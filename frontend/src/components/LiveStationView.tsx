import { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  Play,
  Stop,
  UploadSimple,
  Broadcast,
  Gauge,
  Cpu,
  VideoCamera,
  CheckCircle,
} from "@phosphor-icons/react";
import {
  connectCameraLiveWs,
  fetchCameraLines,
  fetchJobs,
  fetchRegisteredWeights,
  startJob,
  stopJob,
  uploadVideo,
} from "../api/client";
import type {
  CameraRead,
  CountingLineRead,
  HealthCheckResponse,
  LiveWsMessage,
  ModelKey,
  ModelRunRead,
  RegisteredWeightRead,
  UserRole,
  WsConnectionStatus,
} from "../types/api";
import { VN6_LABELS, VN6_ORDER } from "../types/api";
import { TwoGateCanvas } from "./TwoGateCanvas";
import {
  EmptyState,
  InlineErrorBanner,
  LicenseBadge,
  RunStatusBadge,
  SectionHeader,
  SkeletonPanel,
  formatNum,
} from "./StatusUi";

interface LiveStationViewProps {
  health: HealthCheckResponse | null;
  cameras: CameraRead[];
  selectedCameraId: string;
  onSelectCamera: (cameraId: string) => void;
  loadingInitial: boolean;
  onReloadSystem: () => void;
  userRole?: UserRole;
}

export function LiveStationView({
  health,
  cameras,
  selectedCameraId,
  onSelectCamera,
  loadingInitial,
  onReloadSystem,
  userRole,
}: LiveStationViewProps) {
  const isAuditor = userRole === "auditor";
  const [lines, setLines] = useState<CountingLineRead[]>([]);
  const [loadingLines, setLoadingLines] = useState(false);
  const [jobs, setJobs] = useState<ModelRunRead[]>([]);
  const [liveData, setLiveData] = useState<LiveWsMessage | null>(null);
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>("connecting");

  // Worker Form State
  const catalog = health?.model_catalog ?? [];
  const [modelKey, setModelKey] = useState<ModelKey>("d_fine");
  const [variant, setVariant] = useState<string>("nano");
  const [registeredWeights, setRegisteredWeights] = useState<RegisteredWeightRead[]>([]);
  const [weightsMode, setWeightsMode] = useState<"finetuned" | "coco">("coco");
  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [maxFramesText, setMaxFramesText] = useState<string>("120");
  const [uploadedVideoPath, setUploadedVideoPath] = useState<string | null>(null);
  const [uploadedFilename, setUploadedFilename] = useState<string>("");
  const [uploading, setUploading] = useState(false);
  const [submittingJob, setSubmittingJob] = useState(false);
  const [stoppingJob, setStoppingJob] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedCamera = useMemo(
    () => cameras.find((c) => c.id === selectedCameraId) ?? cameras[0] ?? null,
    [cameras, selectedCameraId],
  );

  const activeLine = useMemo(
    () => lines.find((l) => l.is_active) ?? lines[0] ?? null,
    [lines],
  );

  const selectedModelSpec = useMemo(
    () => catalog.find((m) => m.key === modelKey) ?? catalog[0] ?? null,
    [catalog, modelKey],
  );

  const activeRegisteredWeight = useMemo(
    () =>
      registeredWeights.find((w) => w.model_key === modelKey && w.available) ?? null,
    [registeredWeights, modelKey],
  );

  // Fetch registered fine-tuned VN-6 weights on mount
  useEffect(() => {
    let cancelled = false;
    fetchRegisteredWeights()
      .then((weights) => {
        if (cancelled) return;
        setRegisteredWeights(weights);
        const initialReg = weights.find(
          (w) => w.model_key === modelKey && w.available,
        );
        if (initialReg) {
          setWeightsMode("finetuned");
          setConfThreshold(initialReg.best_conf);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setRegisteredWeights([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleModelKeyChange = (nextKey: ModelKey) => {
    setModelKey(nextKey);
    const matched = registeredWeights.find(
      (w) => w.model_key === nextKey && w.available,
    );
    if (matched) {
      setWeightsMode("finetuned");
      setConfThreshold(matched.best_conf);
    } else {
      setWeightsMode("coco");
    }
  };

  // Sync variant options when model changes
  useEffect(() => {
    if (!selectedModelSpec) return;
    if (!selectedModelSpec.variants.includes(variant)) {
      setVariant(selectedModelSpec.variants[0] ?? "nano");
    }
  }, [selectedModelSpec, variant]);

  const activeCameraId = selectedCamera?.id ?? "";

  // Fetch lines + jobs when camera changes and clear uploaded video selection
  useEffect(() => {
    setUploadedVideoPath(null);
    setUploadedFilename("");
    if (!activeCameraId) return;
    let cancelled = false;
    setLoadingLines(true);
    Promise.all([
      fetchCameraLines(activeCameraId),
      fetchJobs(activeCameraId, 10),
    ])
      .then(([cameraLines, cameraJobs]) => {
        if (cancelled) return;
        setLines(cameraLines);
        setJobs(cameraJobs);
      })
      .catch((err) => {
        if (!cancelled) {
          setActionError(err instanceof Error ? err.message : "Lỗi tải thông tin camera.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingLines(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeCameraId]);

  // Connect live WebSocket for selected camera
  useEffect(() => {
    if (!activeCameraId) return;
    setLiveData(null);
    const disconnect = connectCameraLiveWs(
      activeCameraId,
      (payload) => {
        setLiveData(payload);
      },
      (status) => {
        setWsStatus(status);
      },
      500,
    );
    return () => {
      disconnect();
    };
  }, [activeCameraId]);

  const activeRunId = useMemo(() => {
    if (liveData !== null) {
      if (
        liveData.active_run &&
        ["pending", "running", "stopping"].includes(liveData.active_run.status)
      ) {
        return liveData.active_run.run_id;
      }
      return null;
    }
    const runningFromJobs = jobs.find((j) =>
      ["pending", "running", "stopping"].includes(j.status),
    );
    return runningFromJobs?.id ?? null;
  }, [liveData, jobs]);

  const isWorkerRunning = activeRunId !== null;

  const handleUploadClick = () => {
    if (isAuditor) return;
    fileInputRef.current?.click();
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (isAuditor) return;
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const res = await uploadVideo(file);
      setUploadedVideoPath(res.saved_path);
      setUploadedFilename(res.filename);
      setActionSuccess(
        `Đã tải lên video ${res.filename} (${(res.size_bytes / (1024 * 1024)).toFixed(2)} MB).`,
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Upload video thất bại.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleStartJob = async () => {
    if (!selectedCamera || isAuditor) return;
    setSubmittingJob(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      const parsedFrames = maxFramesText.trim() ? Number(maxFramesText.trim()) : null;
      const maxFramesVal =
        parsedFrames !== null && Number.isFinite(parsedFrames) && parsedFrames >= 1
          ? Math.floor(parsedFrames)
          : null;

      const useFinetuned =
        weightsMode === "finetuned" && activeRegisteredWeight !== null;

      const created = await startJob({
        camera_id: selectedCamera.id,
        model_key: modelKey,
        variant,
        weights_path: useFinetuned ? activeRegisteredWeight.weights_path : null,
        coco_to_vn6: !useFinetuned,
        conf_threshold: confThreshold,
        video_path: uploadedVideoPath || null,
        max_frames: maxFramesVal,
        line_id: activeLine?.id ?? null,
      });
      setJobs((prev) => [created, ...prev]);
      setActionSuccess(`Đã khởi chạy Worker AI (Run ID: ${created.id.slice(0, 8)}).`);
      onReloadSystem();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Không thể khởi chạy Worker AI.");
    } finally {
      setSubmittingJob(false);
    }
  };

  const handleStopJob = async () => {
    if (!activeRunId || isAuditor) return;
    setStoppingJob(true);
    setActionError(null);
    try {
      const updated = await stopJob(activeRunId);
      setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
      setActionSuccess(`Đã gửi lệnh dừng Worker (Trạng thái: ${updated.status}).`);
      onReloadSystem();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Không thể dừng Worker.");
    } finally {
      setStoppingJob(false);
    }
  };

  if (loadingInitial) {
    return (
      <div className="space-y-4">
        <SkeletonPanel lines={3} />
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="lg:col-span-8">
            <SkeletonPanel lines={10} />
          </div>
          <div className="lg:col-span-4">
            <SkeletonPanel lines={10} />
          </div>
        </div>
      </div>
    );
  }

  if (!selectedCamera) {
    return (
      <EmptyState
        title="Chưa có camera nào được đăng ký"
        description="Vui lòng kiểm tra kết nối FastAPI Backend hoặc thêm camera mới ở tab Hệ Thống & Worker."
        action={
          <button
            type="button"
            onClick={onReloadSystem}
            className="cursor-pointer rounded-[2px] border border-[#0E0F11] bg-[#0E0F11] px-4 py-2 text-xs font-semibold text-white active:translate-y-[1px]"
          >
            Tải lại danh sách Camera
          </button>
        }
      />
    );
  }

  // Derive directional counts cleanly from liveData
  const inboundKey = activeLine?.direction_name ?? "inbound_north_to_south";
  const outboundKey = activeLine?.outbound_direction_name ?? "outbound_south_to_north";
  const inboundCount =
    liveData?.counts_by_direction?.[inboundKey] ??
    Object.entries(liveData?.counts_by_direction ?? {})
      .filter(([k]) => k.includes("inbound"))
      .reduce((acc, [, v]) => acc + v, 0);
  const outboundCount =
    liveData?.counts_by_direction?.[outboundKey] ??
    Object.entries(liveData?.counts_by_direction ?? {})
      .filter(([k]) => k.includes("outbound"))
      .reduce((acc, [, v]) => acc + v, 0);
  const totalCount = liveData?.total_count ?? 0;

  const processedFrames = liveData?.active_run?.processed_frames ?? 0;
  const totalFrames = liveData?.active_run?.total_frames ?? 0;
  const progressPct =
    totalFrames > 0 ? Math.min(100, Math.round((processedFrames / totalFrames) * 100)) : 0;

  const detFps =
    liveData?.latest_health?.fps_detector ??
    liveData?.active_run?.avg_detector_fps ??
    0;
  const e2eFps =
    liveData?.latest_health?.fps_e2e ?? liveData?.active_run?.avg_e2e_fps ?? 0;
  const vramMb = liveData?.latest_health?.gpu_mem_mb ?? 0;

  return (
    <div className="space-y-4">
      <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
        <SectionHeader
          title="Giám Sát Trạm Thu Phí & Hiệu Chuẩn Vạch 2 Cổng"
          subtitle="Điều khiển Isolated Inference Worker và hiệu chuẩn trực tiếp Vòng Từ Ảo Two-Gate (Entry / Exit)."
          actions={
            <div className="flex items-center gap-2">
              <span
                className={`font-mono-telemetry inline-flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border px-2.5 py-1 text-[11px] font-semibold uppercase ${
                  wsStatus === "connected"
                    ? "border-[#0D7A5F] bg-[#ECFDF5] text-[#0D7A5F]"
                    : "border-[#B45309] bg-[#FFFBEB] text-[#B45309]"
                }`}
              >
                <Broadcast size={14} weight="bold" />
                {wsStatus === "connected" ? "LIVE WS · 500ms" : "Đang kết nối WS..."}
              </span>
            </div>
          }
        />
      </div>

      {actionError ? <InlineErrorBanner message={actionError} /> : null}
      {actionSuccess ? (
        <div className="flex items-center gap-2 rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-4 py-2.5 text-xs font-medium text-[#0D7A5F]">
          <CheckCircle size={16} weight="bold" />
          <span>{actionSuccess}</span>
        </div>
      ) : null}

      {/* Main 12-Column Split */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left 8 Cols: Interactive Two-Gate Canvas + Live Crossing Stream */}
        <div className="space-y-4 lg:col-span-8">
          {loadingLines ? (
            <SkeletonPanel lines={8} />
          ) : (
            <TwoGateCanvas
              cameraId={selectedCamera.id}
              cameraCode={selectedCamera.camera_code}
              activeLine={activeLine}
              fallbackWidth={selectedCamera.frame_width}
              fallbackHeight={selectedCamera.frame_height}
              isWorkerRunning={isWorkerRunning}
              readOnly={isAuditor}
              onLineSaved={(updated) => {
                setLines((prev) => {
                  const exists = prev.some((item) => item.id === updated.id);
                  return exists
                    ? prev.map((item) => (item.id === updated.id ? updated : item))
                    : [updated, ...prev];
                });
              }}
            />
          )}

          {/* Live Crossing Events Strip */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex items-center justify-between border-b border-[#D4D3CC] px-4 py-2.5">
              <h3 className="text-xs font-bold tracking-wide text-[#0E0F11] uppercase">
                Sự Kiện Cắt Vạch Gần Nhất (Live Stream)
              </h3>
              <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                10 sự kiện mới nhất
              </span>
            </div>
            {liveData?.recent_events && liveData.recent_events.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#D4D3CC] bg-[#F4F4F0] text-[11px] font-semibold text-[#52555A] uppercase">
                      <th className="px-3 py-2">Thời gian UTC</th>
                      <th className="px-3 py-2">Track ID</th>
                      <th className="px-3 py-2">Nhóm Xe VN-6</th>
                      <th className="px-3 py-2">Hướng</th>
                      <th className="px-3 py-2 text-right">Độ tin cậy</th>
                      <th className="px-3 py-2 text-right">Frame</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#D4D3CC]">
                    {liveData.recent_events.map((ev) => (
                      <tr key={ev.id} className="hover:bg-[#F4F4F0]/60">
                        <td className="font-mono-telemetry px-3 py-2 text-[#52555A]">
                          {ev.crossed_at.slice(11, 19)}Z
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 font-semibold text-[#0E0F11]">
                          #{ev.track_id}
                        </td>
                        <td className="px-3 py-2 font-medium text-[#0E0F11]">
                          {VN6_LABELS[ev.vehicle_class] ?? ev.vehicle_class}
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`font-mono-telemetry inline-flex rounded-[2px] border px-1.5 py-0.5 text-[10px] font-semibold ${
                              ev.direction.includes("inbound")
                                ? "border-[#0D7A5F] bg-[#ECFDF5] text-[#0D7A5F]"
                                : "border-[#B45309] bg-[#FFFBEB] text-[#B45309]"
                            }`}
                          >
                            {ev.direction.includes("inbound") ? "CHIỀU VÀO" : "CHIỀU RA"}
                          </span>
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right text-[#0E0F11]">
                          {(ev.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right text-[#52555A]">
                          {ev.frame_idx}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="px-4 py-6 text-center text-xs text-[#52555A]">
                Chưa có sự kiện cắt vạch nào trong phiên chạy hiện tại. Nhấn Chạy Đếm AI để bắt đầu suy luận.
              </div>
            )}
          </div>
        </div>

        {/* Right 4 Cols: Worker Control & Live Telemetry */}
        <div className="space-y-4 lg:col-span-4">
          {/* Worker Job Control Card */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex items-center justify-between border-b border-[#D4D3CC] px-4 py-3">
              <div className="flex items-center gap-2">
                <Cpu size={17} weight="bold" className="text-[#0E0F11]" />
                <h2 className="text-sm font-bold text-[#0E0F11]">
                  Điều Khiển Worker AI
                </h2>
              </div>
              {liveData?.active_run ? (
                <RunStatusBadge status={liveData.active_run.status} />
              ) : null}
            </div>

            <div className="space-y-3.5 p-4">
              {/* Camera Selector */}
              <div>
                <label
                  htmlFor="live-camera-select"
                  className="mb-1 block text-xs font-semibold text-[#0E0F11]"
                >
                  Camera / Làn thu phí
                </label>
                <div className="relative">
                  <select
                    id="live-camera-select"
                    value={selectedCamera.id}
                    onChange={(e) => onSelectCamera(e.target.value)}
                    className="w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-medium text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
                  >
                    {cameras.map((cam) => (
                      <option key={cam.id} value={cam.id}>
                        {cam.camera_code} · {cam.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {/* Model Selector + License Badge */}
              <div>
                <label
                  htmlFor="live-model-select"
                  className="mb-1 block text-xs font-semibold text-[#0E0F11]"
                >
                  Mô hình nhận diện (4-Model Benchmark)
                </label>
                <select
                  id="live-model-select"
                  value={modelKey}
                  onChange={(e) => handleModelKeyChange(e.target.value as ModelKey)}
                  className="w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-medium text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
                >
                  {catalog.map((spec) => (
                    <option key={spec.key} value={spec.key}>
                      {spec.display_name} ({spec.license})
                    </option>
                  ))}
                </select>
                {selectedModelSpec ? (
                  <div className="mt-1.5 flex items-center justify-between">
                    <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                      {selectedModelSpec.family}
                    </span>
                    <LicenseBadge
                      license={selectedModelSpec.license}
                      commercialSafe={selectedModelSpec.commercial_safe}
                    />
                  </div>
                ) : null}
              </div>

              {/* Weight Mode Selector */}
              <div className="rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0] p-2.5">
                <span className="mb-1.5 block text-[11px] font-bold tracking-wide text-[#0E0F11] uppercase">
                  Chế độ trọng số (Weights)
                </span>
                <div className="grid grid-cols-1 gap-1.5">
                  <button
                    type="button"
                    disabled={!activeRegisteredWeight}
                    onClick={() => {
                      if (!activeRegisteredWeight) return;
                      setWeightsMode("finetuned");
                      setConfThreshold(activeRegisteredWeight.best_conf);
                    }}
                    className={`flex cursor-pointer items-center justify-between rounded-[2px] border px-2.5 py-2 text-left text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      weightsMode === "finetuned" && activeRegisteredWeight
                        ? "border-[#0D7A5F] bg-[#ECFDF5] text-[#0D7A5F]"
                        : "border-[#D4D3CC] bg-white text-[#0E0F11] hover:border-[#0E0F11]"
                    }`}
                  >
                    <span>Trọng số VN-6 Fine-tuned (Khuyên dùng)</span>
                    <span className="font-mono-telemetry text-[10px] font-bold uppercase">
                      {activeRegisteredWeight ? "READY" : "N/A"}
                    </span>
                  </button>

                  <button
                    type="button"
                    onClick={() => setWeightsMode("coco")}
                    className={`flex cursor-pointer items-center justify-between rounded-[2px] border px-2.5 py-2 text-left text-xs font-semibold transition ${
                      weightsMode === "coco" || !activeRegisteredWeight
                        ? "border-[#0E0F11] bg-white text-[#0E0F11]"
                        : "border-[#D4D3CC] bg-white text-[#52555A] hover:border-[#0E0F11]"
                    }`}
                  >
                    <span>COCO Pretrained (Zero-shot)</span>
                    <span className="font-mono-telemetry text-[10px] font-semibold uppercase">
                      ZERO-SHOT
                    </span>
                  </button>
                </div>

                {weightsMode === "finetuned" && activeRegisteredWeight ? (
                  <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 border-t border-[#D4D3CC] pt-2">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-[#52555A]">Val F1</span>
                      <span className="font-mono-telemetry font-bold text-[#0D7A5F]">
                        {formatNum(activeRegisteredWeight.val_f1, 4)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-[#52555A]">mAP@50</span>
                      <span className="font-mono-telemetry font-bold text-[#0E0F11]">
                        {activeRegisteredWeight.golden_map50 !== null
                          ? formatNum(activeRegisteredWeight.golden_map50, 4)
                          : "--"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-[#52555A]">Recipe</span>
                      <span
                        className="font-mono-telemetry max-w-[110px] truncate font-semibold text-[#0E0F11]"
                        title={activeRegisteredWeight.recipe_id}
                      >
                        {activeRegisteredWeight.recipe_id}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-[#52555A]">Epochs</span>
                      <span className="font-mono-telemetry font-bold text-[#0E0F11]">
                        {activeRegisteredWeight.epochs}
                      </span>
                    </div>
                  </div>
                ) : null}
              </div>

              {/* Variant + Max Frames */}
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="live-variant-select"
                    className="mb-1 block text-xs font-semibold text-[#0E0F11]"
                  >
                    Biến thể (Variant)
                  </label>
                  <select
                    id="live-variant-select"
                    value={variant}
                    onChange={(e) => setVariant(e.target.value)}
                    className="font-mono-telemetry w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-medium text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
                  >
                    {(selectedModelSpec?.variants ?? ["nano", "small"]).map((v) => (
                      <option key={v} value={v}>
                        {v}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="live-max-frames"
                    className="mb-1 block text-xs font-semibold text-[#0E0F11]"
                  >
                    Giới hạn Frame
                  </label>
                  <input
                    id="live-max-frames"
                    type="number"
                    min={1}
                    value={maxFramesText}
                    onChange={(e) => setMaxFramesText(e.target.value)}
                    placeholder="Trống = Full video"
                    className="font-mono-telemetry w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
                  />
                </div>
              </div>

              {/* Confidence Threshold Slider */}
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label
                    htmlFor="live-conf-range"
                    className="text-xs font-semibold text-[#0E0F11]"
                  >
                    Ngưỡng Confidence
                  </label>
                  <span className="font-mono-telemetry text-xs font-bold text-[#D92B2B]">
                    {confThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  id="live-conf-range"
                  type="range"
                  min={0.15}
                  max={0.5}
                  step={0.05}
                  value={confThreshold}
                  onChange={(e) => setConfThreshold(Number(e.target.value))}
                  className="w-full accent-[#D92B2B]"
                />
                <div className="font-mono-telemetry flex justify-between text-[10px] text-[#52555A]">
                  <span>0.15 (Nhạy cao)</span>
                  <span>0.50 (Chặt)</span>
                </div>
              </div>

              {/* Upload Video */}
              <div className="border-t border-[#D4D3CC] pt-3">
                <label className="mb-1.5 block text-xs font-semibold text-[#0E0F11]">
                  Nguồn video kiểm thử (MP4 / AVI / MOV / MKV)
                </label>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime,video/x-matroska"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={uploading || isAuditor}
                    title={
                      isAuditor
                        ? "Tài khoản Kiểm toán (auditor) chỉ có quyền xem, không thể tải lên video."
                        : undefined
                    }
                    onClick={handleUploadClick}
                    className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0] px-3 py-2 text-xs font-semibold text-[#0E0F11] transition hover:bg-[#E7E6DF] disabled:cursor-not-allowed disabled:opacity-50 active:translate-y-[1px]"
                  >
                    <UploadSimple size={14} weight="bold" />
                    {uploading ? "Đang tải..." : "Upload video MP4/AVI/MOV/MKV"}
                  </button>
                </div>
                <p className="font-mono-telemetry mt-1.5 truncate text-[11px] text-[#52555A]">
                  {uploadedFilename
                    ? `File đã chọn: ${uploadedFilename}`
                    : `Mặc định camera: ${selectedCamera.stream_uri}`}
                </p>
              </div>

              {isAuditor ? (
                <div className="rounded-[2px] border border-[#C2410C] bg-[#FFFBEB] px-3 py-2 text-[11px] font-medium text-[#C2410C]">
                  Chế độ Kiểm toán (auditor): chỉ cho phép theo dõi telemetry trực tiếp và xuất báo cáo, khóa thao tác Worker và sửa vạch đếm.
                </div>
              ) : null}

              {/* Start / Stop Actions */}
              <div className="grid grid-cols-2 gap-2 border-t border-[#D4D3CC] pt-3">
                <button
                  type="button"
                  disabled={submittingJob || isWorkerRunning || isAuditor}
                  title={
                    isAuditor
                      ? "Tài khoản Kiểm toán (auditor) không có quyền khởi chạy Worker."
                      : undefined
                  }
                  onClick={handleStartJob}
                  className="inline-flex cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#D92B2B] bg-[#D92B2B] px-3 py-2.5 text-xs font-bold text-white transition hover:bg-[#B91C1C] disabled:cursor-not-allowed disabled:opacity-50 active:translate-y-[1px]"
                >
                  <Play size={14} weight="fill" />
                  {submittingJob ? "Đang khởi chạy..." : "Chạy Đếm AI"}
                </button>

                <button
                  type="button"
                  disabled={!isWorkerRunning || stoppingJob || isAuditor}
                  title={
                    isAuditor
                      ? "Tài khoản Kiểm toán (auditor) không có quyền dừng Worker."
                      : undefined
                  }
                  onClick={handleStopJob}
                  className="inline-flex cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#0E0F11] bg-white px-3 py-2.5 text-xs font-bold text-[#0E0F11] transition hover:bg-[#0E0F11] hover:text-white disabled:cursor-not-allowed disabled:opacity-40 active:translate-y-[1px]"
                >
                  <Stop size={14} weight="fill" />
                  {stoppingJob ? "Đang dừng..." : "Dừng Worker"}
                </button>
              </div>
            </div>
          </div>

          {/* Live Telemetry & Progress Card */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex items-center justify-between border-b border-[#D4D3CC] px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Gauge size={16} weight="bold" className="text-[#D92B2B]" />
                <h3 className="text-xs font-bold tracking-wide text-[#0E0F11] uppercase">
                  Telemetry Suy Luận Trực Tiếp
                </h3>
              </div>
              <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                {liveData?.active_run
                  ? `${liveData.active_run.model_key}/${liveData.active_run.variant}`
                  : "IDLE"}
              </span>
            </div>

            {/* Frame Progress */}
            <div className="border-b border-[#D4D3CC] px-4 py-3">
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="font-medium text-[#52555A]">Tiến độ khung hình</span>
                <span className="font-mono-telemetry font-bold text-[#0E0F11]">
                  {processedFrames} / {totalFrames} ({progressPct}%)
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0]">
                <div
                  className="h-full bg-[#D92B2B] transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </div>

            {/* FPS & VRAM Grid */}
            <div className="grid grid-cols-3 gap-px border-b border-[#D4D3CC] bg-[#D4D3CC]">
              <div className="bg-white px-3 py-2.5">
                <span className="block text-[10px] font-semibold text-[#52555A] uppercase">
                  detFPS
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-sm font-bold text-[#0E0F11]">
                  {formatNum(detFps, 1)}
                </span>
              </div>
              <div className="bg-white px-3 py-2.5">
                <span className="block text-[10px] font-semibold text-[#52555A] uppercase">
                  e2eFPS
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-sm font-bold text-[#0E0F11]">
                  {formatNum(e2eFps, 1)}
                </span>
              </div>
              <div className="bg-white px-3 py-2.5">
                <span className="block text-[10px] font-semibold text-[#52555A] uppercase">
                  VRAM (MB)
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-sm font-bold text-[#0E0F11]">
                  {formatNum(vramMb, 0)}
                </span>
              </div>
            </div>

            {/* 2-Direction KPI Counters */}
            <div className="grid grid-cols-3 gap-px border-b border-[#D4D3CC] bg-[#D4D3CC]">
              <motion.div
                key={`in-${inboundCount}`}
                initial={{ opacity: 0.75 }}
                animate={{ opacity: 1 }}
                transition={{ duration: 0.2 }}
                className="bg-white px-3 py-3"
              >
                <span className="block text-[10px] font-semibold text-[#0D7A5F] uppercase">
                  Chiều vào
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-xl font-bold text-[#0D7A5F]">
                  {inboundCount}
                </span>
              </motion.div>

              <motion.div
                key={`out-${outboundCount}`}
                initial={{ opacity: 0.75 }}
                animate={{ opacity: 1 }}
                transition={{ duration: 0.2 }}
                className="bg-white px-3 py-3"
              >
                <span className="block text-[10px] font-semibold text-[#B45309] uppercase">
                  Chiều ra
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-xl font-bold text-[#B45309]">
                  {outboundCount}
                </span>
              </motion.div>

              <motion.div
                key={`tot-${totalCount}`}
                initial={{ opacity: 0.75 }}
                animate={{ opacity: 1 }}
                transition={{ duration: 0.2 }}
                className="bg-white px-3 py-3"
              >
                <span className="block text-[10px] font-semibold text-[#0E0F11] uppercase">
                  Tổng lượt
                </span>
                <span className="font-mono-telemetry mt-0.5 block text-xl font-bold text-[#0E0F11]">
                  {totalCount}
                </span>
              </motion.div>
            </div>

            {/* 6-Class Compact Live Grid */}
            <div className="p-3">
              <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold text-[#52555A] uppercase">
                <VideoCamera size={13} weight="bold" />
                <span>Phân loại 6 nhóm phương tiện VN</span>
              </div>
              <div className="grid grid-cols-2 gap-px border border-[#D4D3CC] bg-[#D4D3CC]">
                {VN6_ORDER.map((clsKey) => (
                  <div
                    key={clsKey}
                    className="flex items-center justify-between bg-white px-2.5 py-2"
                  >
                    <span className="text-xs font-medium text-[#0E0F11]">
                      {VN6_LABELS[clsKey]}
                    </span>
                    <span className="font-mono-telemetry text-xs font-bold text-[#0E0F11]">
                      {liveData?.counts_by_class?.[clsKey] ?? 0}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
