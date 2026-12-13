import { useEffect, useRef, useState } from "react";
import { DownloadSimple, Image as ImageIcon, WarningCircle, X } from "@phosphor-icons/react";
import { fetchEventSnapshotObjectUrl } from "../api/client";
import { VN6_LABELS } from "../types/api";
import { formatUtcShort } from "./StatusUi";

export interface EvidenceSnapshotEvent {
  id: string;
  crossed_at: string;
  track_id: number;
  vehicle_class: string;
  direction: string;
  confidence: number;
  frame_idx?: number;
  dwell_ms?: number;
  snapshot_path?: string | null;
  snapshot_url?: string | null;
  ocr_tag?: string | null;
}

interface EvidenceSnapshotModalProps {
  event: EvidenceSnapshotEvent | null;
  onClose: () => void;
}

export function EvidenceSnapshotModal({ event, onClose }: EvidenceSnapshotModalProps) {
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeUrlRef = useRef<string | null>(null);

  useEffect(() => {
    if (!event) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [event, onClose]);

  useEffect(() => {
    if (!event) {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
      setImageUrl(null);
      setError(null);
      setLoading(false);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    setImageUrl(null);

    fetchEventSnapshotObjectUrl(event.id)
      .then((objUrl) => {
        if (cancelled) {
          URL.revokeObjectURL(objUrl);
          return;
        }
        if (activeUrlRef.current && activeUrlRef.current !== objUrl) {
          URL.revokeObjectURL(activeUrlRef.current);
        }
        activeUrlRef.current = objUrl;
        setImageUrl(objUrl);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Không thể tải ảnh bằng chứng cho sự kiện này.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
    };
  }, [event]);

  if (!event) return null;

  const isInbound = event.direction.toLowerCase().includes("inbound");
  const classLabel = VN6_LABELS[event.vehicle_class] ?? event.vehicle_class;

  const handleDownload = () => {
    if (!imageUrl) return;
    const safeClass = event.vehicle_class.replace(/[^a-z0-9_-]/gi, "_");
    const filename = `evidence_${safeClass}_track${event.track_id}_${event.id.slice(0, 8)}.jpg`;
    const anchor = document.createElement("a");
    anchor.href = imageUrl;
    anchor.download = filename;
    anchor.style.display = "none";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Ảnh bằng chứng ${classLabel} #${event.track_id}`}
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#18181B]/35 p-4 backdrop-blur-[2px]"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-2xl overflow-hidden rounded-2xl border border-[#EAE9E4] bg-white shadow-[0_20px_50px_rgba(24,24,27,0.16)]"
      >
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b border-[#F1F0EC] bg-[#FBFBF9] px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#EAE9E4] bg-white text-[#18181B]">
              <ImageIcon size={16} weight="duotone" />
            </span>
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-[#18181B]">
                Ảnh bằng chứng cắt vạch · {classLabel}
              </h3>
              <p className="font-mono-telemetry truncate text-[11px] text-[#6B6A65]">
                Event {event.id.slice(0, 8)} · {formatUtcShort(event.crossed_at)}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!imageUrl || loading}
              onClick={handleDownload}
              className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#18181B] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-[#323236] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
            >
              <DownloadSimple size={14} weight="bold" />
              Tải ảnh (.jpg)
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Đóng"
              className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-[#EAE9E4] bg-white p-1.5 text-[#52525B] transition hover:bg-[#F7F6F2] hover:text-[#18181B]"
            >
              <X size={15} weight="bold" />
            </button>
          </div>
        </div>

        {/* Metadata Badges */}
        <div className="flex flex-wrap items-center gap-1.5 border-b border-[#F1F0EC] bg-white px-5 py-3">
          <span className="inline-flex items-center rounded-md border border-[#EAE9E4] bg-[#FBFBF9] px-2.5 py-1 text-xs font-semibold text-[#18181B]">
            {classLabel}
          </span>
          <span
            className={`font-mono-telemetry inline-flex items-center rounded-md border px-2.5 py-1 text-[11px] font-semibold ${
              isInbound
                ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                : "border-[#F5DCAC] bg-[#FEF6E7] text-[#9A5B13]"
            }`}
          >
            {isInbound ? "VÀO (IN)" : "RA (OUT)"}
          </span>
          <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#EAE9E4] bg-white px-2 py-1 text-[11px] font-medium text-[#18181B]">
            Track #{event.track_id}
          </span>
          <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#EAE9E4] bg-white px-2 py-1 text-[11px] font-medium text-[#52525B]">
            Tin cậy {(event.confidence * 100).toFixed(1)}%
          </span>
          {typeof event.dwell_ms === "number" ? (
            <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#EAE9E4] bg-white px-2 py-1 text-[11px] text-[#6B6A65]">
              Dwell {event.dwell_ms.toFixed(0)} ms
            </span>
          ) : null}
          {typeof event.frame_idx === "number" ? (
            <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#EAE9E4] bg-white px-2 py-1 text-[11px] text-[#6B6A65]">
              Frame {event.frame_idx}
            </span>
          ) : null}
          {event.ocr_tag ? (
            <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#18181B] bg-[#18181B] px-2 py-1 text-[11px] font-semibold text-white">
              OCR: {event.ocr_tag}
            </span>
          ) : null}
        </div>

        {/* JPEG Viewer Stage */}
        <div className="flex min-h-[280px] max-h-[65vh] items-center justify-center bg-[#F7F6F2] p-4">
          {loading ? (
            <div className="flex flex-col items-center gap-2 text-xs text-[#6B6A65]">
              <div className="h-5 w-5 animate-spin rounded-full border-2 border-[#EAE9E4] border-t-[#18181B]" />
              <span>Đang tải ảnh bằng chứng JPEG...</span>
            </div>
          ) : error ? (
            <div className="flex max-w-md flex-col items-center gap-2 rounded-xl border border-[#F5C2C0] bg-[#FDECEC] px-5 py-4 text-center text-xs text-[#B42318]">
              <WarningCircle size={20} weight="fill" />
              <p className="font-medium">{error}</p>
            </div>
          ) : imageUrl ? (
            <img
              src={imageUrl}
              alt={`Ảnh bằng chứng ${classLabel} #${event.track_id}`}
              className="max-h-[58vh] w-auto max-w-full rounded-xl border border-[#EAE9E4] bg-white object-contain shadow-sm"
            />
          ) : (
            <div className="text-xs text-[#8B8A84]">
              Không có ảnh bằng chứng đính kèm cho sự kiện này.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
