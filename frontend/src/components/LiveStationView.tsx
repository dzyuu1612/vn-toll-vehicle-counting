import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  Play,
  Stop,
  UploadSimple,
  CheckCircle,
  CaretDown,
  CaretRight,
  Sliders,
  Image as ImageIcon,
  FilmStrip,
  Webcam,
  Broadcast,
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
  AlertRuleRead,
  CameraRead,
  CountingLineRead,
  HealthCheckResponse,
  InferenceBackend,
  LiveWsMessage,
  ModelKey,
  ModelRunRead,
  RegisteredWeightRead,
  UserRole,
  WsConnectionStatus,
} from "../types/api";
import { VN6_LABELS, VN6_ORDER } from "../types/api";
import { TwoGateCanvas } from "./TwoGateCanvas";
import { AlertConfigPanel } from "./AlertConfigPanel";
import {
  EvidenceSnapshotModal,
  type EvidenceSnapshotEvent,
} from "./EvidenceSnapshotModal";
import {
  RealtimeAlertToast,
  playAlertChime,
  type AlertToastItem,
} from "./RealtimeAlertToast";
import {
  EmptyState,
  InlineErrorBanner,
  LicenseBadge,
  RunStatusBadge,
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
  const [modelKey, setModelKey] = useState<ModelKey>("rt_detr_v2");
  const [variant, setVariant] = useState<string>("nano");
  const [inferenceBackend, setInferenceBackend] = useState<InferenceBackend>("auto");
  const [registeredWeights, setRegisteredWeights] = useState<RegisteredWeightRead[]>([]);
  const [weightsMode, setWeightsMode] = useState<"finetuned" | "coco">("coco");
  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [maxFramesText, setMaxFramesText] = useState<string>("120");
  const [sourceMode, setSourceMode] = useState<"video" | "webcam" | "rtsp">("video");
  const [webcamIndex, setWebcamIndex] = useState<number>(0);
  const [rtspUrl, setRtspUrl] = useState<string>("");
  const [uploadedVideoPath, setUploadedVideoPath] = useState<string | null>(null);
  const [uploadedFilename, setUploadedFilename] = useState<string>("");
  const [uploading, setUploading] = useState(false);
  const [submittingJob, setSubmittingJob] = useState(false);
  const [stoppingJob, setStoppingJob] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // Realtime Alert Toast & Evidence Snapshot Viewer State
  const [alertRule, setAlertRule] = useState<AlertRuleRead | null>(null);
  const [toasts, setToasts] = useState<AlertToastItem[]>([]);
  const [inspectedEvent, setInspectedEvent] = useState<EvidenceSnapshotEvent | null>(null);
  const seenEventIdsRef = useRef<Set<string>>(new Set());
  const wsSeededRef = useRef<boolean>(false);

  // Progressive disclosure toggles ("cái nào cần thì show ra")
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showEvents, setShowEvents] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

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
          setConfThreshold(Math.min(initialReg.best_conf, 0.35));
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
      setConfThreshold(Math.min(matched.best_conf, 0.35));
    } else {
      setWeightsMode("coco");
    }
  };

  useEffect(() => {
    if (!selectedModelSpec) return;
    if (!selectedModelSpec.variants.includes(variant)) {
      setVariant(selectedModelSpec.variants[0] ?? "nano");
    }
  }, [selectedModelSpec, variant]);

  const activeCameraId = selectedCamera?.id ?? "";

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

  useEffect(() => {
    if (!activeCameraId) return;
    setLiveData(null);
    seenEventIdsRef.current.clear();
    wsSeededRef.current = false;
    setToasts([]);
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

  // Live Toast Engine: seed initial batch to avoid spamming old events, then alert on new crossings
  useEffect(() => {
    if (!liveData) return;
    const events = liveData.recent_events ?? [];
    if (!wsSeededRef.current) {
      for (const ev of events) {
        seenEventIdsRef.current.add(ev.id);
      }
      wsSeededRef.current = true;
      return;
    }

    const freshEvents = events.filter((ev) => !seenEventIdsRef.current.has(ev.id));
    if (freshEvents.length === 0) return;

    for (const ev of freshEvents) {
      seenEventIdsRef.current.add(ev.id);
    }

    const isMasterEnabled = alertRule ? alertRule.enabled : true;
    const isPopupEnabled = alertRule ? alertRule.popup_enabled : true;
    const isSoundEnabled = alertRule ? alertRule.sound_enabled : true;
    if (!isMasterEnabled || !isPopupEnabled) return;

    const classFilters = alertRule?.filter_classes ?? [];
    const dirFilters = alertRule?.filter_directions ?? [];

    const matched = freshEvents.filter((ev) => {
      const classOk =
        classFilters.length === 0 || classFilters.includes(ev.vehicle_class);
      const dirOk =
        dirFilters.length === 0 ||
        dirFilters.some((d) =>
          ev.direction.toLowerCase().includes(d.toLowerCase()),
        );
      return classOk && dirOk;
    });

    if (matched.length === 0) return;

    const now = Date.now();
    setToasts((prev) => {
      const additions: AlertToastItem[] = matched.map((ev) => ({
        id: ev.id,
        event: ev,
        createdAt: now,
      }));
      return [...additions, ...prev].slice(0, 3);
    });

    if (isSoundEnabled) {
      const newest = matched[0];
      playAlertChime(newest.direction.toLowerCase().includes("inbound"));
    }
  }, [liveData, alertRule]);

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
        `Đã tải lên ${res.filename} (${(res.size_bytes / (1024 * 1024)).toFixed(1)} MB).`,
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Upload video thất bại.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleSelectSourceMode = (mode: "video" | "webcam" | "rtsp") => {
    setSourceMode(mode);
    setActionError(null);
    if (mode === "webcam" || mode === "rtsp") {
      setMaxFramesText("");
    }
  };

  const handleStartJob = async () => {
    if (!selectedCamera || isAuditor) return;
    let resolvedVideoPath: string | null = uploadedVideoPath || null;
    if (sourceMode === "webcam") {
      resolvedVideoPath = `webcam://${webcamIndex}`;
    } else if (sourceMode === "rtsp") {
      const trimmedRtsp = rtspUrl.trim();
      if (!trimmedRtsp) {
        setActionError("Vui lòng nhập đường dẫn Camera RTSP (ví dụ: rtsp://user:pass@ip:554/stream).");
        return;
      }
      resolvedVideoPath = trimmedRtsp;
    }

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
        inference_backend: inferenceBackend,
        weights_path: useFinetuned ? activeRegisteredWeight.weights_path : null,
        coco_to_vn6: !useFinetuned,
        conf_threshold: confThreshold,
        video_path: resolvedVideoPath,
        max_frames: maxFramesVal,
        line_id: activeLine?.id ?? null,
      });
      setJobs((prev) => [created, ...prev]);
      setActionSuccess(`Đang chạy đếm AI (${created.id.slice(0, 8)}).`);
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
      setActionSuccess("Đã dừng phiên chạy AI.");
      onReloadSystem();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Không thể dừng Worker.");
    } finally {
      setStoppingJob(false);
    }
  };

  if (loadingInitial) {
    return (
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-8">
          <SkeletonPanel lines={10} />
        </div>
        <div className="lg:col-span-4">
          <SkeletonPanel lines={8} />
        </div>
      </div>
    );
  }

  if (!selectedCamera) {
    return (
      <EmptyState
        title="Chưa có camera nào được đăng ký"
        description="Vui lòng kiểm tra kết nối FastAPI Backend hoặc thêm camera mới ở tab Hệ thống."
        action={
          <button
            type="button"
            onClick={onReloadSystem}
            className="cursor-pointer rounded-lg bg-[#18181B] px-4 py-2 text-xs font-medium text-white active:scale-[0.98]"
          >
            Tải lại danh sách
          </button>
        }
      />
    );
  }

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
  const recentEvents = liveData?.recent_events ?? [];

  return (
    <div className="space-y-4">
      {actionError ? <InlineErrorBanner message={actionError} /> : null}
      {actionSuccess ? (
        <div className="flex items-center gap-2 rounded-xl border border-[#CBE8DA] bg-[#EDF7F2] px-4 py-2.5 text-xs font-medium text-[#0F6B50]">
          <CheckCircle size={15} weight="fill" />
          <span>{actionSuccess}</span>
        </div>
      ) : null}

      {/* Main Clean 12-Column Layout */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 8 Cols: Video Canvas + Minimal IN/OUT Counter Bar + Collapsible Events */}
        <div className="space-y-4 lg:col-span-8">
          {loadingLines ? (
            <SkeletonPanel lines={9} />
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

          {/* Clean Horizontal IN / OUT & 6-Class Counter Strip */}
          <div className="rounded-2xl border border-[#EAE9E4] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              {/* Primary 3 Counters */}
              <div className="flex shrink-0 items-center gap-5">
                <motion.div
                  key={`in-${inboundCount}`}
                  initial={{ opacity: 0.7 }}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.18 }}
                  className="whitespace-nowrap"
                >
                  <span className="block text-[11px] font-medium text-[#0F6B50]">
                    Vào (IN)
                  </span>
                  <span className="font-mono-telemetry text-2xl font-semibold tracking-tight text-[#0F6B50]">
                    {inboundCount}
                  </span>
                </motion.div>

                <div className="h-8 w-px bg-[#EAE9E4]" />

                <motion.div
                  key={`out-${outboundCount}`}
                  initial={{ opacity: 0.7 }}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.18 }}
                  className="whitespace-nowrap"
                >
                  <span className="block text-[11px] font-medium text-[#9A5B13]">
                    Ra (OUT)
                  </span>
                  <span className="font-mono-telemetry text-2xl font-semibold tracking-tight text-[#9A5B13]">
                    {outboundCount}
                  </span>
                </motion.div>

                <div className="h-8 w-px bg-[#EAE9E4]" />

                <motion.div
                  key={`tot-${totalCount}`}
                  initial={{ opacity: 0.7 }}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.18 }}
                  className="whitespace-nowrap"
                >
                  <span className="block text-[11px] font-medium text-[#6B6A65]">
                    Tổng xe
                  </span>
                  <span className="font-mono-telemetry text-2xl font-semibold tracking-tight text-[#18181B]">
                    {totalCount}
                  </span>
                </motion.div>
              </div>

              {/* Compact 6-Class Chips */}
              <div className="flex flex-wrap items-center gap-1.5">
                {VN6_ORDER.map((clsKey) => {
                  const val = liveData?.counts_by_class?.[clsKey] ?? 0;
                  return (
                    <span
                      key={clsKey}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
                        val > 0
                          ? "border-[#EAE9E4] bg-[#FEF6E7] font-medium text-[#18181B]"
                          : "border-[#F1F0EC] bg-[#FBFBF9] text-[#8B8A84]"
                      }`}
                    >
                      <span>{VN6_LABELS[clsKey]}</span>
                      <span className="font-mono-telemetry font-semibold">{val}</span>
                    </span>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Progressive Disclosure: Crossing Events Log */}
          <div className="overflow-hidden rounded-2xl border border-[#EAE9E4] bg-white shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
            <button
              type="button"
              onClick={() => setShowEvents((v) => !v)}
              className="flex w-full cursor-pointer items-center justify-between px-4 py-3 text-left transition hover:bg-[#FBFBF9]"
            >
              <div className="flex items-center gap-2">
                {showEvents ? (
                  <CaretDown size={14} weight="bold" className="text-[#6B6A65]" />
                ) : (
                  <CaretRight size={14} weight="bold" className="text-[#6B6A65]" />
                )}
                <span className="text-xs font-semibold text-[#18181B]">
                  Nhật ký xe cắt vạch
                </span>
                <span className="font-mono-telemetry rounded-full bg-[#F7F6F2] px-2 py-0.5 text-[11px] font-medium text-[#6B6A65]">
                  {recentEvents.length}
                </span>
              </div>
              <span className="text-[11px] text-[#8B8A84]">
                {showEvents ? "Thu gọn" : "Xem chi tiết"}
              </span>
            </button>

            {showEvents ? (
              recentEvents.length > 0 ? (
                <div className="overflow-x-auto border-t border-[#F1F0EC]">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#F1F0EC] bg-[#FBFBF9] text-[11px] font-medium text-[#6B6A65]">
                        <th className="px-4 py-2">Thời gian</th>
                        <th className="px-4 py-2">ID</th>
                        <th className="px-4 py-2">Loại xe</th>
                        <th className="px-4 py-2">Hướng</th>
                        <th className="px-4 py-2 text-right">Tin cậy</th>
                        <th className="px-4 py-2 text-right">Frame</th>
                        <th className="px-4 py-2 text-right">Ảnh</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F1F0EC]">
                      {recentEvents.map((ev) => {
                        const hasSnapshot = Boolean(ev.snapshot_url || ev.snapshot_path);
                        return (
                          <tr key={ev.id} className="hover:bg-[#FBFBF9]">
                            <td className="font-mono-telemetry px-4 py-2 text-[#6B6A65]">
                              {ev.crossed_at.slice(11, 19)}Z
                            </td>
                            <td className="font-mono-telemetry px-4 py-2 font-medium text-[#18181B]">
                              #{ev.track_id}
                            </td>
                            <td className="px-4 py-2 font-medium text-[#18181B]">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span>{VN6_LABELS[ev.vehicle_class] ?? ev.vehicle_class}</span>
                                {ev.ocr_tag ? (
                                  <span className="font-mono-telemetry inline-flex items-center rounded border border-[#18181B] bg-[#18181B] px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-white">
                                    {ev.ocr_tag}
                                  </span>
                                ) : null}
                              </div>
                            </td>
                            <td className="px-4 py-2">
                              <span
                                className={`font-mono-telemetry inline-flex rounded-full px-2 py-0.5 text-[10px] font-medium ${
                                  ev.direction.includes("inbound")
                                    ? "bg-[#EDF7F2] text-[#0F6B50]"
                                    : "bg-[#FEF6E7] text-[#9A5B13]"
                                }`}
                              >
                                {ev.direction.includes("inbound") ? "IN" : "OUT"}
                              </span>
                            </td>
                            <td className="font-mono-telemetry px-4 py-2 text-right text-[#18181B]">
                              {(ev.confidence * 100).toFixed(1)}%
                            </td>
                            <td className="font-mono-telemetry px-4 py-2 text-right text-[#6B6A65]">
                              {ev.frame_idx}
                            </td>
                            <td className="px-4 py-2 text-right">
                              {hasSnapshot ? (
                                <button
                                  type="button"
                                  onClick={() => setInspectedEvent(ev)}
                                  className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[#EAE9E4] bg-white px-2 py-0.5 text-[11px] font-medium text-[#18181B] transition hover:border-[#18181B] hover:bg-[#FBFBF9]"
                                >
                                  <ImageIcon size={12} weight="regular" />
                                  Ảnh
                                </button>
                              ) : (
                                <span className="text-[11px] text-[#A1A1AA]">--</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="border-t border-[#F1F0EC] px-4 py-6 text-center text-xs text-[#8B8A84]">
                  Chưa có xe nào cắt qua vạch. Nhấn Chạy Đếm AI để bắt đầu.
                </div>
              )
            ) : null}
          </div>
        </div>

        {/* Right 4 Cols: Focused Minimal Control Panel */}
        <div className="space-y-4 lg:col-span-4">
          <div className="rounded-2xl border border-[#EAE9E4] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.03)]">
            <div className="flex items-center justify-between gap-2 pb-4">
              <h2 className="text-sm font-semibold text-[#18181B]">
                Cấu hình chạy AI
              </h2>
              <div className="flex items-center gap-1.5">
                {liveData?.active_run ? (
                  <RunStatusBadge status={liveData.active_run.status} />
                ) : null}
                <span
                  className={`h-2 w-2 rounded-full ${
                    wsStatus === "connected" ? "bg-[#10B981]" : "bg-[#F59E0B]"
                  }`}
                  title={wsStatus === "connected" ? "Live WebSocket 500ms" : "Đang kết nối WS"}
                />
              </div>
            </div>

            <div className="space-y-4">
              {/* Camera Selector */}
              <div>
                <label
                  htmlFor="live-camera-select"
                  className="mb-1.5 block text-xs font-medium text-[#52525B]"
                >
                  Camera / Làn xe
                </label>
                <select
                  id="live-camera-select"
                  value={selectedCamera.id}
                  onChange={(e) => onSelectCamera(e.target.value)}
                  className="w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs font-medium text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none"
                >
                  {cameras.map((cam) => (
                    <option key={cam.id} value={cam.id}>
                      {cam.name} ({cam.camera_code})
                    </option>
                  ))}
                </select>
              </div>

              {/* Model Selector */}
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <label
                    htmlFor="live-model-select"
                    className="text-xs font-medium text-[#52525B]"
                  >
                    Mô hình nhận diện
                  </label>
                  {selectedModelSpec ? (
                    <LicenseBadge
                      license={selectedModelSpec.license}
                      commercialSafe={selectedModelSpec.commercial_safe}
                    />
                  ) : null}
                </div>
                <select
                  id="live-model-select"
                  value={modelKey}
                  onChange={(e) => handleModelKeyChange(e.target.value as ModelKey)}
                  className="w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs font-medium text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none"
                >
                  {catalog.map((spec) => (
                    <option key={spec.key} value={spec.key}>
                      {spec.display_name} ({spec.license})
                    </option>
                  ))}
                </select>
                {weightsMode === "finetuned" && activeRegisteredWeight ? (
                  <p className="font-mono-telemetry mt-1.5 text-[11px] text-[#0F6B50]">
                    VN-6 Fine-tuned · F1 {formatNum(activeRegisteredWeight.val_f1, 3)}
                    {activeRegisteredWeight.golden_map50 !== null
                      ? ` · mAP@50 ${(activeRegisteredWeight.golden_map50 * 100).toFixed(1)}%`
                      : ""}
                  </p>
                ) : (
                  <p className="font-mono-telemetry mt-1.5 text-[11px] text-[#8B8A84]">
                    COCO Pretrained (Zero-shot)
                  </p>
                )}
              </div>

              {/* Inference Backend Selector */}
              <div>
                <label
                  htmlFor="live-backend-select"
                  className="mb-1.5 block text-xs font-medium text-[#52525B]"
                >
                  Động cơ suy luận (Backend)
                </label>
                <select
                  id="live-backend-select"
                  value={inferenceBackend}
                  onChange={(e) => setInferenceBackend(e.target.value as InferenceBackend)}
                  className="w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs font-medium text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none"
                >
                  <option value="auto">Tự động (Auto)</option>
                  <option value="openvino">OpenVINO CPU (Nhanh nhất CPU)</option>
                  <option value="onnxruntime">ONNX Runtime</option>
                  <option value="pytorch">PyTorch GPU</option>
                </select>
              </div>

              {/* Quick Source Mode Switcher: Video / Webcam / RTSP */}
              <div>
                <span className="mb-1.5 block text-xs font-medium text-[#52525B]">
                  Nguồn hình ảnh
                </span>
                <div className="mb-2 grid grid-cols-3 gap-1 rounded-lg border border-[#EAE9E4] bg-[#FBFBF9] p-1">
                  <button
                    type="button"
                    disabled={isAuditor}
                    onClick={() => handleSelectSourceMode("video")}
                    className={`inline-flex cursor-pointer items-center justify-center gap-1 rounded-md px-2 py-1.5 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      sourceMode === "video"
                        ? "bg-white text-[#18181B] shadow-[0_1px_2px_rgba(24,24,27,0.08)]"
                        : "text-[#6B6A65] hover:text-[#18181B]"
                    }`}
                  >
                    <FilmStrip size={13} weight="regular" />
                    <span>Video</span>
                  </button>
                  <button
                    type="button"
                    disabled={isAuditor}
                    onClick={() => handleSelectSourceMode("webcam")}
                    className={`inline-flex cursor-pointer items-center justify-center gap-1 rounded-md px-2 py-1.5 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      sourceMode === "webcam"
                        ? "bg-white text-[#18181B] shadow-[0_1px_2px_rgba(24,24,27,0.08)]"
                        : "text-[#6B6A65] hover:text-[#18181B]"
                    }`}
                  >
                    <Webcam size={13} weight="regular" />
                    <span>Webcam</span>
                  </button>
                  <button
                    type="button"
                    disabled={isAuditor}
                    onClick={() => handleSelectSourceMode("rtsp")}
                    className={`inline-flex cursor-pointer items-center justify-center gap-1 rounded-md px-2 py-1.5 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      sourceMode === "rtsp"
                        ? "bg-white text-[#18181B] shadow-[0_1px_2px_rgba(24,24,27,0.08)]"
                        : "text-[#6B6A65] hover:text-[#18181B]"
                    }`}
                  >
                    <Broadcast size={13} weight="regular" />
                    <span>RTSP</span>
                  </button>
                </div>

                {sourceMode === "video" ? (
                  <>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime,video/x-matroska"
                      onChange={handleFileChange}
                      className="hidden"
                    />
                    <button
                      type="button"
                      disabled={uploading || isAuditor}
                      onClick={handleUploadClick}
                      className="flex w-full cursor-pointer items-center justify-between rounded-lg border border-dashed border-[#DFDDD6] bg-[#FBFBF9] px-3 py-2 text-xs font-medium text-[#3F3F46] transition hover:border-[#18181B] hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <span className="inline-flex min-w-0 items-center gap-2 truncate">
                        <UploadSimple size={14} weight="regular" className="shrink-0 text-[#6B6A65]" />
                        <span className="truncate">
                          {uploading
                            ? "Đang tải video..."
                            : uploadedFilename || "Chọn video MP4 / AVI / MOV (mặc định: mẫu)"}
                        </span>
                      </span>
                    </button>
                  </>
                ) : sourceMode === "webcam" ? (
                  <div className="flex items-center justify-between gap-2 rounded-lg border border-[#EAE9E4] bg-[#FBFBF9] px-3 py-2">
                    <span className="font-mono-telemetry text-[11px] text-[#52525B]">
                      webcam://{webcamIndex} · Chạy liên tục
                    </span>
                    <div className="flex items-center gap-1">
                      {[0, 1, 2].map((idx) => (
                        <button
                          key={idx}
                          type="button"
                          disabled={isAuditor}
                          onClick={() => setWebcamIndex(idx)}
                          className={`font-mono-telemetry h-6 w-6 cursor-pointer rounded-md border text-[11px] font-semibold transition ${
                            webcamIndex === idx
                              ? "border-[#18181B] bg-[#18181B] text-white"
                              : "border-[#EAE9E4] bg-white text-[#52525B] hover:bg-[#F7F6F2]"
                          }`}
                        >
                          {idx}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <input
                      type="text"
                      disabled={isAuditor}
                      value={rtspUrl}
                      onChange={(e) => setRtspUrl(e.target.value)}
                      placeholder="rtsp://user:pass@192.168.1.10:554/stream1"
                      className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none disabled:opacity-50"
                    />
                    <p className="text-[10px] text-[#8B8A84]">
                      Chế độ giám sát 24/7 liên tục (tự động kết nối lại nếu mất tín hiệu).
                    </p>
                  </div>
                )}
              </div>

              {isAuditor ? (
                <div className="rounded-lg border border-[#F5DCAC] bg-[#FEF6E7] px-3 py-2 text-[11px] text-[#9A5B13]">
                  Tài khoản Kiểm toán (chỉ xem): khóa điều khiển Worker và sửa vạch.
                </div>
              ) : null}

              {/* Primary CTA */}
              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={submittingJob || isWorkerRunning || isAuditor}
                  onClick={handleStartJob}
                  className="inline-flex flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#18181B] px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#323236] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
                >
                  <Play size={14} weight="fill" />
                  {submittingJob ? "Đang khởi chạy..." : "Chạy Đếm AI"}
                </button>

                {isWorkerRunning ? (
                  <button
                    type="button"
                    disabled={stoppingJob || isAuditor}
                    onClick={handleStopJob}
                    className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#F5C2C0] bg-[#FDECEC] px-3.5 py-2.5 text-xs font-semibold text-[#B42318] transition hover:bg-[#FAD7D5] disabled:cursor-not-allowed disabled:opacity-50 active:scale-[0.98]"
                  >
                    <Stop size={14} weight="fill" />
                    {stoppingJob ? "Đang dừng..." : "Dừng"}
                  </button>
                ) : null}
              </div>

              {/* Progressive Disclosure: Advanced Settings */}
              <div className="border-t border-[#F1F0EC] pt-3">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="flex w-full cursor-pointer items-center justify-between text-xs font-medium text-[#6B6A65] transition hover:text-[#18181B]"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Sliders size={13} weight="regular" />
                    Tùy chỉnh nâng cao
                  </span>
                  <span className="font-mono-telemetry text-[11px] text-[#8B8A84]">
                    conf {confThreshold.toFixed(2)} · {maxFramesText || "full"}f
                  </span>
                </button>

                {showAdvanced ? (
                  <div className="mt-3 space-y-3.5 rounded-xl border border-[#F1F0EC] bg-[#FBFBF9] p-3.5">
                    {/* Weights Toggle */}
                    <div>
                      <span className="mb-1.5 block text-[11px] font-medium text-[#52525B]">
                        Trọng số (Weights)
                      </span>
                      <div className="grid grid-cols-2 gap-1.5">
                        <button
                          type="button"
                          disabled={!activeRegisteredWeight}
                          onClick={() => {
                            if (!activeRegisteredWeight) return;
                            setWeightsMode("finetuned");
                            setConfThreshold(Math.min(activeRegisteredWeight.best_conf, 0.35));
                          }}
                          className={`cursor-pointer rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-45 ${
                            weightsMode === "finetuned" && activeRegisteredWeight
                              ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                              : "border-[#EAE9E4] bg-white text-[#52525B]"
                          }`}
                        >
                          VN-6 Fine-tuned
                        </button>
                        <button
                          type="button"
                          onClick={() => setWeightsMode("coco")}
                          className={`cursor-pointer rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                            weightsMode === "coco" || !activeRegisteredWeight
                              ? "border-[#18181B] bg-white text-[#18181B]"
                              : "border-[#EAE9E4] bg-white text-[#6B6A65]"
                          }`}
                        >
                          COCO Zero-shot
                        </button>
                      </div>
                    </div>

                    {/* Variant + Max Frames */}
                    <div className="grid grid-cols-2 gap-2.5">
                      <div>
                        <label
                          htmlFor="live-variant-select"
                          className="mb-1 block text-[11px] font-medium text-[#52525B]"
                        >
                          Biến thể
                        </label>
                        <select
                          id="live-variant-select"
                          value={variant}
                          onChange={(e) => setVariant(e.target.value)}
                          className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none"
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
                          className="mb-1 block text-[11px] font-medium text-[#52525B]"
                        >
                          Giới hạn frame
                        </label>
                        <input
                          id="live-max-frames"
                          type="number"
                          min={1}
                          value={maxFramesText}
                          onChange={(e) => setMaxFramesText(e.target.value)}
                          placeholder="Full"
                          className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none"
                        />
                      </div>
                    </div>

                    {/* Confidence Slider */}
                    <div>
                      <div className="mb-1 flex items-center justify-between text-[11px]">
                        <label htmlFor="live-conf-range" className="font-medium text-[#52525B]">
                          Ngưỡng tin cậy (Confidence)
                        </label>
                        <span className="font-mono-telemetry font-semibold text-[#18181B]">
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
                        className="w-full accent-[#18181B]"
                      />
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          </div>

          {/* Collapsible Alert & 24/7 Surveillance Config Panel */}
          <AlertConfigPanel
            cameraId={selectedCamera.id}
            readOnly={isAuditor}
            onRuleChange={setAlertRule}
          />

          {/* Minimal Live Performance Strip (only expands full metrics when a run exists) */}
          {liveData?.active_run ? (
            <div className="rounded-2xl border border-[#EAE9E4] bg-white p-4 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-[#52525B]">Tiến độ xử lý</span>
                <span className="font-mono-telemetry font-semibold text-[#18181B]">
                  {processedFrames} / {totalFrames} ({progressPct}%)
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#F1F0EC]">
                <div
                  className="h-full rounded-full bg-[#18181B] transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <div className="mt-3.5 grid grid-cols-3 gap-2 border-t border-[#F1F0EC] pt-3">
                <div>
                  <span className="block text-[10px] text-[#8B8A84]">detFPS</span>
                  <span className="font-mono-telemetry text-xs font-semibold text-[#18181B]">
                    {formatNum(detFps, 1)}
                  </span>
                </div>
                <div>
                  <span className="block text-[10px] text-[#8B8A84]">e2eFPS</span>
                  <span className="font-mono-telemetry text-xs font-semibold text-[#18181B]">
                    {formatNum(e2eFps, 1)}
                  </span>
                </div>
                <div>
                  <span className="block text-[10px] text-[#8B8A84]">VRAM</span>
                  <span className="font-mono-telemetry text-xs font-semibold text-[#18181B]">
                    {formatNum(vramMb, 0)} MB
                  </span>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      </div>

      {/* Top-right Realtime Crossing Alert Toasts */}
      <RealtimeAlertToast
        toasts={toasts}
        onDismiss={dismissToast}
        onInspect={(ev) => setInspectedEvent(ev)}
      />

      {/* Full Evidence Snapshot Modal */}
      <EvidenceSnapshotModal
        event={inspectedEvent}
        onClose={() => setInspectedEvent(null)}
      />
    </div>
  );
}
