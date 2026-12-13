import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import {
  ArrowsLeftRight,
  ArrowsDownUp,
  ArrowCounterClockwise,
  CheckCircle,
  FloppyDisk,
  Camera,
  LockSimple,
  SlidersHorizontal,
} from "@phosphor-icons/react";
import { fetchCameraSnapshotObjectUrl, saveCameraLine } from "../api/client";
import type { CountingLineRead, Point2D } from "../types/api";

type HandleId = "entry_0" | "entry_1" | "exit_0" | "exit_1";

interface TwoGateCanvasProps {
  cameraId: string;
  cameraCode: string;
  activeLine: CountingLineRead | null;
  fallbackWidth: number;
  fallbackHeight: number;
  isWorkerRunning: boolean;
  readOnly?: boolean;
  onLineSaved: (updated: CountingLineRead) => void;
}

function clampInt(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.round(value)));
}

function defaultTwoGate(w: number, h: number): {
  entry: [Point2D, Point2D];
  exit: [Point2D, Point2D];
} {
  const x1 = clampInt(w * 0.125, 0, w);
  const x2 = clampInt(w * 0.875, 0, w);
  const yEntry = clampInt(h * 0.52, 0, h);
  const yExit = clampInt(h * 0.72, 0, h);
  return {
    entry: [
      [x1, yEntry],
      [x2, yEntry],
    ],
    exit: [
      [x1, yExit],
      [x2, yExit],
    ],
  };
}

export function TwoGateCanvas({
  cameraId,
  cameraCode,
  activeLine,
  fallbackWidth,
  fallbackHeight,
  isWorkerRunning,
  readOnly = false,
  onLineSaved,
}: TwoGateCanvasProps) {
  const refWidth = activeLine?.ref_width || fallbackWidth || 1280;
  const refHeight = activeLine?.ref_height || fallbackHeight || 720;

  const [entryLine, setEntryLine] = useState<[Point2D, Point2D]>(() =>
    activeLine?.entry_line ?? defaultTwoGate(refWidth, refHeight).entry,
  );
  const [exitLine, setExitLine] = useState<[Point2D, Point2D]>(() =>
    activeLine?.exit_line ?? defaultTwoGate(refWidth, refHeight).exit,
  );
  const [bidirectional, setBidirectional] = useState<boolean>(
    activeLine?.bidirectional ?? true,
  );
  const [showCoords, setShowCoords] = useState<boolean>(false);
  const [draggingHandle, setDraggingHandle] = useState<HandleId | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveToast, setSaveToast] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [snapshotTs, setSnapshotTs] = useState<number>(() => Date.now());
  const [snapshotUrl, setSnapshotUrl] = useState<string | null>(null);
  const [snapshotError, setSnapshotError] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef<HandleId | null>(null);
  const saveToastTimerRef = useRef<number | null>(null);
  const activeSnapshotUrlRef = useRef<string | null>(null);
  const snapshotInFlightRef = useRef<boolean>(false);

  useEffect(() => {
    return () => {
      if (saveToastTimerRef.current !== null) {
        window.clearTimeout(saveToastTimerRef.current);
      }
      if (activeSnapshotUrlRef.current) {
        URL.revokeObjectURL(activeSnapshotUrlRef.current);
        activeSnapshotUrlRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (activeLine) {
      setEntryLine([
        [...activeLine.entry_line[0]] as Point2D,
        [...activeLine.entry_line[1]] as Point2D,
      ]);
      setExitLine([
        [...activeLine.exit_line[0]] as Point2D,
        [...activeLine.exit_line[1]] as Point2D,
      ]);
      setBidirectional(activeLine.bidirectional);
    } else {
      const def = defaultTwoGate(refWidth, refHeight);
      setEntryLine(def.entry);
      setExitLine(def.exit);
      setBidirectional(true);
    }
    setSaveError(null);
  }, [activeLine, refWidth, refHeight]);

  useEffect(() => {
    if (activeSnapshotUrlRef.current) {
      URL.revokeObjectURL(activeSnapshotUrlRef.current);
      activeSnapshotUrlRef.current = null;
    }
    setSnapshotUrl(null);
    setSnapshotError(false);
    setSnapshotTs(Date.now());
  }, [cameraId]);

  useEffect(() => {
    if (!cameraId) return;
    let cancelled = false;
    snapshotInFlightRef.current = true;
    fetchCameraSnapshotObjectUrl(cameraId, snapshotTs)
      .then((objUrl) => {
        if (cancelled) {
          URL.revokeObjectURL(objUrl);
          return;
        }
        if (activeSnapshotUrlRef.current && activeSnapshotUrlRef.current !== objUrl) {
          URL.revokeObjectURL(activeSnapshotUrlRef.current);
        }
        activeSnapshotUrlRef.current = objUrl;
        setSnapshotError(false);
        setSnapshotUrl(objUrl);
      })
      .catch(() => {
        if (!cancelled) {
          setSnapshotError(true);
        }
      })
      .finally(() => {
        snapshotInFlightRef.current = false;
      });

    return () => {
      cancelled = true;
    };
  }, [cameraId, snapshotTs]);

  useEffect(() => {
    if (!isWorkerRunning) return;
    const timer = window.setInterval(() => {
      if (snapshotInFlightRef.current) return;
      setSnapshotError(false);
      setSnapshotTs(Date.now());
    }, 400);
    return () => window.clearInterval(timer);
  }, [isWorkerRunning]);

  const handleSwapDirection = () => {
    if (readOnly) return;
    setEntryLine(exitLine);
    setExitLine(entryLine);
    setSaveToast(null);
  };

  const clientToSvgPoint = (clientX: number, clientY: number): Point2D | null => {
    const svgEl = svgRef.current;
    if (!svgEl) return null;
    const rect = svgEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const rawX = ((clientX - rect.left) / rect.width) * refWidth;
    const rawY = ((clientY - rect.top) / rect.height) * refHeight;
    return [clampInt(rawX, 0, refWidth), clampInt(rawY, 0, refHeight)];
  };

  const handlePointerDown = (
    handle: HandleId,
    e: ReactPointerEvent<SVGCircleElement>,
  ) => {
    if (readOnly) return;
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = handle;
    setDraggingHandle(handle);
    setSaveToast(null);
  };

  const handlePointerMove = (
    handle: HandleId,
    e: ReactPointerEvent<SVGCircleElement>,
  ) => {
    if (draggingRef.current !== handle) return;
    const pt = clientToSvgPoint(e.clientX, e.clientY);
    if (!pt) return;
    if (handle === "entry_0") {
      setEntryLine((prev) => [pt, prev[1]]);
    } else if (handle === "entry_1") {
      setEntryLine((prev) => [prev[0], pt]);
    } else if (handle === "exit_0") {
      setExitLine((prev) => [pt, prev[1]]);
    } else {
      setExitLine((prev) => [prev[0], pt]);
    }
  };

  const handlePointerUp = (
    handle: HandleId,
    e: ReactPointerEvent<SVGCircleElement>,
  ) => {
    if (draggingRef.current === handle) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      draggingRef.current = null;
      setDraggingHandle(null);
    }
  };

  const handleResetDefault = () => {
    if (readOnly) return;
    const def = defaultTwoGate(refWidth, refHeight);
    setEntryLine(def.entry);
    setExitLine(def.exit);
    setBidirectional(true);
    setSaveToast(null);
    setSaveError(null);
  };

  const handleSave = async () => {
    if (readOnly) return;
    setSaving(true);
    setSaveError(null);
    setSaveToast(null);
    try {
      const updated = await saveCameraLine(cameraId, {
        line_code: activeLine?.line_code ?? "virtual_loop_01",
        name: "Vòng Từ Ảo 2 Cổng",
        direction_name: activeLine?.direction_name ?? "inbound_north_to_south",
        outbound_direction_name:
          activeLine?.outbound_direction_name ?? "outbound_south_to_north",
        bidirectional,
        entry_line: entryLine,
        exit_line: exitLine,
        ref_width: refWidth,
        ref_height: refHeight,
        is_active: true,
      });
      onLineSaved(updated);
      setSaveToast("Đã lưu tọa độ vạch 2 cổng (Entry / Exit).");
      if (saveToastTimerRef.current !== null) {
        window.clearTimeout(saveToastTimerRef.current);
      }
      saveToastTimerRef.current = window.setTimeout(() => {
        setSaveToast(null);
        saveToastTimerRef.current = null;
      }, 3500);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "Không thể lưu vạch đếm.");
    } finally {
      setSaving(false);
    }
  };

  const entryMid: Point2D = [
    Math.round((entryLine[0][0] + entryLine[1][0]) / 2),
    Math.round((entryLine[0][1] + entryLine[1][1]) / 2),
  ];
  const exitMid: Point2D = [
    Math.round((exitLine[0][0] + exitLine[1][0]) / 2),
    Math.round((exitLine[0][1] + exitLine[1][1]) / 2),
  ];
  const clampedEntryLabelX = clampInt(entryMid[0], 84, Math.max(84, refWidth - 84));
  const clampedEntryLabelY = clampInt(entryMid[1], 32, Math.max(32, refHeight - 14));
  const clampedExitLabelX = clampInt(exitMid[0], 78, Math.max(78, refWidth - 78));
  const clampedExitLabelY = clampInt(exitMid[1], 14, Math.max(14, refHeight - 34));
  const polygonPoints = `${entryLine[0][0]},${entryLine[0][1]} ${entryLine[1][0]},${entryLine[1][1]} ${exitLine[1][0]},${exitLine[1][1]} ${exitLine[0][0]},${exitLine[0][1]}`;

  return (
    <div className="overflow-hidden rounded-2xl border border-[#EAE9E4] bg-white shadow-[0_1px_3px_rgba(15,23,42,0.03)]">
      {/* Compact Minimal Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[#F1F0EC] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-[#18181B]">
            Vạch 2 cổng (Entry / Exit)
          </span>
          <span className="hidden text-[11px] text-[#8B8A84] sm:inline">
            Kéo E1, E2 và X1, X2 để chỉnh vùng đếm
          </span>
          {readOnly ? (
            <span className="font-mono-telemetry inline-flex items-center gap-1 rounded-full border border-[#F5DCAC] bg-[#FEF6E7] px-2.5 py-0.5 text-[10px] font-medium text-[#9A5B13]">
              <LockSimple size={11} weight="fill" />
              Chỉ xem
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={readOnly}
            onClick={handleSwapDirection}
            title="Đảo hướng Entry / Exit"
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-1.5 text-xs font-medium text-[#52525B] transition hover:bg-[#F7F6F2] hover:text-[#18181B] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
          >
            <ArrowsDownUp size={13} weight="regular" />
            <span className="hidden sm:inline">Đảo chiều</span>
          </button>

          <button
            type="button"
            disabled={readOnly}
            onClick={() => {
              if (readOnly) return;
              setBidirectional((v) => !v);
              setSaveToast(null);
            }}
            title="Bật hoặc tắt đếm cả 2 chiều IN và OUT"
            className={`inline-flex cursor-pointer items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98] ${
              bidirectional
                ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                : "border-[#EAE9E4] bg-white text-[#6B6A65]"
            }`}
          >
            <ArrowsLeftRight size={13} weight="regular" />
            <span>{bidirectional ? "2 chiều" : "1 chiều"}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              setSnapshotError(false);
              setSnapshotTs(Date.now());
            }}
            title="Làm mới khung hình camera"
            className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-[#EAE9E4] bg-white p-1.5 text-[#52525B] transition hover:bg-[#F7F6F2] hover:text-[#18181B] active:scale-[0.98]"
          >
            <Camera size={14} weight="regular" />
          </button>

          <button
            type="button"
            disabled={readOnly}
            onClick={handleResetDefault}
            title="Đặt lại vị trí 2 vạch mặc định"
            className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-[#EAE9E4] bg-white p-1.5 text-[#52525B] transition hover:bg-[#F7F6F2] hover:text-[#18181B] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
          >
            <ArrowCounterClockwise size={14} weight="regular" />
          </button>

          <button
            type="button"
            onClick={() => setShowCoords((v) => !v)}
            title="Hiện/ẩn tọa độ pixel"
            className={`inline-flex cursor-pointer items-center justify-center rounded-lg border p-1.5 transition active:scale-[0.98] ${
              showCoords
                ? "border-[#18181B] bg-[#18181B] text-white"
                : "border-[#EAE9E4] bg-white text-[#52525B] hover:bg-[#F7F6F2]"
            }`}
          >
            <SlidersHorizontal size={14} weight="regular" />
          </button>

          <button
            type="button"
            disabled={saving || readOnly}
            onClick={handleSave}
            className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#18181B] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-[#323236] disabled:cursor-not-allowed disabled:opacity-50 active:scale-[0.98]"
          >
            <FloppyDisk size={13} weight="regular" />
            {saving ? "Đang lưu..." : "Lưu vạch"}
          </button>
        </div>
      </div>

      {/* Feedback Banner */}
      {saveToast ? (
        <div className="flex items-center gap-2 border-b border-[#CBE8DA] bg-[#EDF7F2] px-4 py-2 text-xs font-medium text-[#0F6B50]">
          <CheckCircle size={15} weight="fill" />
          <span>{saveToast}</span>
        </div>
      ) : null}
      {saveError ? (
        <div className="border-b border-[#F5C2C0] bg-[#FDECEC] px-4 py-2 text-xs font-medium text-[#B42318]">
          {saveError}
        </div>
      ) : null}

      {/* Video Stage with Classic Clear Two-Gate Overlay */}
      <div className="relative w-full overflow-hidden bg-[#141416]">
        <div
          className="relative w-full"
          style={{ aspectRatio: `${refWidth} / ${refHeight}` }}
        >
          {!snapshotError && snapshotUrl ? (
            <img
              src={snapshotUrl}
              alt={`Khung hình camera ${cameraCode}`}
              onError={() => setSnapshotError(true)}
              className="block h-full w-full select-none object-fill"
              draggable={false}
            />
          ) : !snapshotError ? (
            <div className="flex h-full w-full flex-col items-center justify-center bg-[#18181B] p-6 text-center text-[#A1A1AA]">
              <p className="font-mono-telemetry text-xs">
                Đang tải khung hình {cameraCode}...
              </p>
            </div>
          ) : (
            <div className="flex h-full w-full flex-col items-center justify-center bg-[#F7F6F2] p-6 text-center text-[#6B6A65]">
              <p className="text-xs font-medium text-[#18181B]">
                Chưa có khung hình xem trước cho {cameraCode}
              </p>
              <p className="mt-1 max-w-md text-xs">
                Nhấn Chạy Đếm AI hoặc upload video để xem luồng trực tiếp. Bạn vẫn có thể kéo chỉnh vạch 2 cổng trên khung {refWidth}x{refHeight}.
              </p>
            </div>
          )}

          <svg
            ref={svgRef}
            viewBox={`0 0 ${refWidth} ${refHeight}`}
            className="absolute inset-0 h-full w-full touch-none select-none"
          >
            <defs>
              <marker
                id="gate-arrow-inbound"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#D92B2B" />
              </marker>
            </defs>

            {/* Classic Translucent Virtual Loop Buffer Zone */}
            <polygon
              points={polygonPoints}
              fill="rgba(13, 122, 95, 0.16)"
              stroke="#52555A"
              strokeWidth={2}
              strokeDasharray="8 6"
            />

            {/* Clear Directional Arrow */}
            <line
              x1={entryMid[0]}
              y1={entryMid[1]}
              x2={exitMid[0]}
              y2={exitMid[1]}
              stroke="#D92B2B"
              strokeWidth={3}
              strokeDasharray="10 6"
              markerEnd="url(#gate-arrow-inbound)"
              markerStart={bidirectional ? "url(#gate-arrow-inbound)" : undefined}
            />

            {/* Entry Gate Line (#0D7A5F) */}
            <line
              x1={entryLine[0][0]}
              y1={entryLine[0][1]}
              x2={entryLine[1][0]}
              y2={entryLine[1][1]}
              stroke="#0D7A5F"
              strokeWidth={5}
              strokeLinecap="round"
            />
            <rect
              x={clampedEntryLabelX - 78}
              y={clampedEntryLabelY - 28}
              width={156}
              height={22}
              rx={5}
              fill="#0D7A5F"
            />
            <text
              x={clampedEntryLabelX}
              y={clampedEntryLabelY - 13}
              textAnchor="middle"
              fill="#FFFFFF"
              fontSize="12"
              fontWeight="700"
              fontFamily="JetBrains Mono Variable, monospace"
            >
              CỔNG VÀO (ENTRY)
            </text>

            {/* Exit Gate Line (#B45309) */}
            <line
              x1={exitLine[0][0]}
              y1={exitLine[0][1]}
              x2={exitLine[1][0]}
              y2={exitLine[1][1]}
              stroke="#B45309"
              strokeWidth={5}
              strokeLinecap="round"
            />
            <rect
              x={clampedExitLabelX - 72}
              y={clampedExitLabelY + 8}
              width={144}
              height={22}
              rx={5}
              fill="#B45309"
            />
            <text
              x={clampedExitLabelX}
              y={clampedExitLabelY + 23}
              textAnchor="middle"
              fill="#FFFFFF"
              fontSize="12"
              fontWeight="700"
              fontFamily="JetBrains Mono Variable, monospace"
            >
              CỔNG RA (EXIT)
            </text>

            {/* Classic 4 Draggable Endpoints (E1, E2, X1, X2) */}
            {(
              [
                { id: "entry_0" as HandleId, pt: entryLine[0], color: "#0D7A5F", label: "E1" },
                { id: "entry_1" as HandleId, pt: entryLine[1], color: "#0D7A5F", label: "E2" },
                { id: "exit_0" as HandleId, pt: exitLine[0], color: "#B45309", label: "X1" },
                { id: "exit_1" as HandleId, pt: exitLine[1], color: "#B45309", label: "X2" },
              ] as const
            ).map((h) => (
              <g key={h.id}>
                <circle
                  cx={h.pt[0]}
                  cy={h.pt[1]}
                  r={draggingHandle === h.id ? 18 : 14}
                  fill="#FFFFFF"
                  stroke={h.color}
                  strokeWidth={4}
                  className={
                    readOnly
                      ? "cursor-default"
                      : "cursor-grab active:cursor-grabbing"
                  }
                  onPointerDown={(e) => handlePointerDown(h.id, e)}
                  onPointerMove={(e) => handlePointerMove(h.id, e)}
                  onPointerUp={(e) => handlePointerUp(h.id, e)}
                  onPointerCancel={(e) => handlePointerUp(h.id, e)}
                />
                <text
                  x={h.pt[0]}
                  y={h.pt[1] + 4}
                  textAnchor="middle"
                  fill="#18181B"
                  fontSize="11"
                  fontWeight="700"
                  pointerEvents="none"
                  fontFamily="JetBrains Mono Variable, monospace"
                >
                  {h.label}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>

      {/* Optional Coordinate Strip (hidden until clicked) */}
      {showCoords ? (
        <div className="grid grid-cols-1 gap-2 border-t border-[#F1F0EC] bg-[#FBFBF9] px-4 py-2.5 text-[11px] sm:grid-cols-2">
          <div className="flex items-center justify-between">
            <span className="font-medium text-[#0F6B50]">Entry Gate (Cổng Vào)</span>
            <span className="font-mono-telemetry text-[#52525B]">
              P1({entryLine[0][0]}, {entryLine[0][1]}) · P2({entryLine[1][0]}, {entryLine[1][1]})
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-medium text-[#9A5B13]">Exit Gate (Cổng Ra)</span>
            <span className="font-mono-telemetry text-[#52525B]">
              P1({exitLine[0][0]}, {exitLine[0][1]}) · P2({exitLine[1][0]}, {exitLine[1][1]})
            </span>
          </div>
        </div>
      ) : null}
    </div>
  );
}
