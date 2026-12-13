import { useEffect, useRef, useState } from "react";
import { Image as ImageIcon, X } from "@phosphor-icons/react";
import { fetchEventSnapshotObjectUrl } from "../api/client";
import { VN6_LABELS } from "../types/api";
import type { EvidenceSnapshotEvent } from "./EvidenceSnapshotModal";

export interface AlertToastItem {
  id: string;
  event: EvidenceSnapshotEvent;
  createdAt: number;
}

let sharedAudioCtx: AudioContext | null = null;

/**
 * Plays a soft two-tone Web Audio API chime for live crossing alerts.
 * Wrapped safely so browser autoplay restrictions never throw uncaught errors.
 */
export function playAlertChime(isInbound: boolean): void {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    if (!sharedAudioCtx) {
      sharedAudioCtx = new AudioCtx();
    }
    const ctx = sharedAudioCtx;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {
        // Autoplay policy blocked before user gesture
      });
    }

    const now = ctx.currentTime;
    const notes = isInbound ? [587.33, 880.0] : [659.25, 493.88];

    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + idx * 0.09);

      const start = now + idx * 0.09;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(0.07, start + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.22);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.24);
    });
  } catch {
    // Gracefully ignore browser AudioContext / autoplay restrictions
  }
}

interface ToastThumbnailProps {
  eventId: string;
  hasSnapshot: boolean;
  alt: string;
}

function ToastThumbnail({ eventId, hasSnapshot, alt }: ToastThumbnailProps) {
  const [thumbUrl, setThumbUrl] = useState<string | null>(null);
  const urlRef = useRef<string | null>(null);

  useEffect(() => {
    if (!hasSnapshot) return;
    let cancelled = false;
    fetchEventSnapshotObjectUrl(eventId)
      .then((objUrl) => {
        if (cancelled) {
          URL.revokeObjectURL(objUrl);
          return;
        }
        urlRef.current = objUrl;
        setThumbUrl(objUrl);
      })
      .catch(() => {
        // Keep clean fallback icon
      });

    return () => {
      cancelled = true;
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current);
        urlRef.current = null;
      }
    };
  }, [eventId, hasSnapshot]);

  if (thumbUrl) {
    return (
      <img
        src={thumbUrl}
        alt={alt}
        className="h-14 w-16 shrink-0 rounded-lg border border-[#EAE9E4] bg-[#F7F6F2] object-cover"
      />
    );
  }

  return (
    <div className="flex h-14 w-16 shrink-0 items-center justify-center rounded-lg border border-[#EAE9E4] bg-[#FBFBF9] text-[#8B8A84]">
      <ImageIcon size={18} weight="duotone" />
    </div>
  );
}

interface ToastCardProps {
  item: AlertToastItem;
  onDismiss: (id: string) => void;
  onInspect: (event: EvidenceSnapshotEvent) => void;
}

function ToastCard({ item, onDismiss, onInspect }: ToastCardProps) {
  const { event } = item;
  const isInbound = event.direction.toLowerCase().includes("inbound");
  const classLabel = VN6_LABELS[event.vehicle_class] ?? event.vehicle_class;
  const hasSnapshot = Boolean(event.snapshot_url || event.snapshot_path);
  const timeText = event.crossed_at.length >= 19 ? `${event.crossed_at.slice(11, 19)}Z` : event.crossed_at;

  useEffect(() => {
    const timer = window.setTimeout(() => {
      onDismiss(item.id);
    }, 5000);
    return () => window.clearTimeout(timer);
  }, [item.id, onDismiss]);

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => onInspect(event)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onInspect(event);
        }
      }}
      className="pointer-events-auto relative flex cursor-pointer items-center gap-3 overflow-hidden rounded-xl border border-[#EAE9E4] bg-white p-2.5 pr-8 shadow-[0_8px_24px_rgba(24,24,27,0.10)] transition hover:border-[#D4D3CC] hover:bg-[#FBFBF9]"
    >
      {/* Left semantic accent bar */}
      <span
        className={`absolute inset-y-0 left-0 w-1 ${
          isInbound ? "bg-[#0F6B50]" : "bg-[#9A5B13]"
        }`}
      />

      <div className="pl-1">
        <ToastThumbnail
          eventId={event.id}
          hasSnapshot={hasSnapshot}
          alt={`${classLabel} #${event.track_id}`}
        />
      </div>

      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="truncate text-xs font-semibold text-[#18181B]">
            {classLabel}
          </span>
          {event.ocr_tag ? (
            <span className="font-mono-telemetry shrink-0 rounded border border-[#18181B] bg-[#18181B] px-1.5 py-0.5 text-[10px] font-semibold tracking-wide text-white">
              {event.ocr_tag}
            </span>
          ) : null}
          <span
            className={`font-mono-telemetry shrink-0 rounded-full px-1.5 py-0.5 text-[10px] font-semibold ${
              isInbound
                ? "bg-[#EDF7F2] text-[#0F6B50]"
                : "bg-[#FEF6E7] text-[#9A5B13]"
            }`}
          >
            {isInbound ? "VÀO (IN)" : "RA (OUT)"}
          </span>
        </div>

        <div className="font-mono-telemetry mt-1 flex items-center gap-2 text-[11px] text-[#6B6A65]">
          <span className="font-medium text-[#18181B]">#{event.track_id}</span>
          <span>·</span>
          <span>{(event.confidence * 100).toFixed(0)}%</span>
          <span>·</span>
          <span>{timeText}</span>
        </div>

        <p className="mt-0.5 text-[10px] text-[#8B8A84]">
          {hasSnapshot ? "Nhấn để xem ảnh bằng chứng" : "Nhấn để xem chi tiết"}
        </p>
      </div>

      <button
        type="button"
        aria-label="Đóng thông báo"
        onClick={(e) => {
          e.stopPropagation();
          onDismiss(item.id);
        }}
        className="absolute top-2 right-2 inline-flex cursor-pointer items-center justify-center rounded-md p-1 text-[#8B8A84] transition hover:bg-[#F1F0EC] hover:text-[#18181B]"
      >
        <X size={13} weight="bold" />
      </button>
    </div>
  );
}

interface RealtimeAlertToastProps {
  toasts: AlertToastItem[];
  onDismiss: (id: string) => void;
  onInspect: (event: EvidenceSnapshotEvent) => void;
}

export function RealtimeAlertToast({
  toasts,
  onDismiss,
  onInspect,
}: RealtimeAlertToastProps) {
  const visible = toasts.slice(0, 3);
  if (visible.length === 0) return null;

  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed top-4 right-4 z-40 flex w-[340px] max-w-[calc(100vw-2rem)] flex-col gap-2.5"
    >
      {visible.map((item) => (
        <ToastCard
          key={item.id}
          item={item}
          onDismiss={onDismiss}
          onInspect={onInspect}
        />
      ))}
    </div>
  );
}
