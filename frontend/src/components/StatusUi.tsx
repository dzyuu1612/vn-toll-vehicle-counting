import type { ReactNode } from "react";
import { WarningCircle, ShieldCheck, Warning, Database } from "@phosphor-icons/react";

export function SectionHeader({
  code,
  title,
  subtitle,
  actions,
}: {
  code?: string;
  title: string;
  subtitle?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 border-b border-[#D4D3CC] bg-white px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          {code ? (
            <span className="font-mono-telemetry inline-flex items-center rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0] px-1.5 py-0.5 text-[11px] font-semibold tracking-wider text-[#52555A] uppercase">
              {code}
            </span>
          ) : null}
          <h1 className="truncate text-base font-bold tracking-tight text-[#0E0F11] sm:text-lg">
            {title}
          </h1>
        </div>
        {subtitle ? (
          <p className="mt-1 text-xs text-[#52555A]">{subtitle}</p>
        ) : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function SkeletonPanel({ lines = 4 }: { lines?: number }) {
  return (
    <div className="rounded-[2px] border border-[#D4D3CC] bg-white p-5">
      <div className="h-4 w-40 animate-pulse rounded-[2px] bg-[#E5E4DD]" />
      <div className="mt-4 space-y-2.5">
        {Array.from({ length: lines }).map((_, idx) => (
          <div
            key={idx}
            className="h-3 animate-pulse rounded-[2px] bg-[#ECECE6]"
            style={{ width: `${88 - (idx % 3) * 14}%` }}
          />
        ))}
      </div>
    </div>
  );
}

export function InlineErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-[2px] border border-[#D92B2B] bg-[#FEF2F2] px-4 py-3 text-xs text-[#0E0F11]"
    >
      <div className="flex items-center gap-2.5">
        <WarningCircle size={18} weight="bold" className="shrink-0 text-[#D92B2B]" />
        <span className="font-medium">{message}</span>
      </div>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="cursor-pointer whitespace-nowrap rounded-[2px] border border-[#D92B2B] bg-white px-3 py-1 text-xs font-semibold text-[#D92B2B] transition hover:bg-[#D92B2B] hover:text-white active:translate-y-[1px]"
        >
          Thử lại
        </button>
      ) : null}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-[2px] border border-dashed border-[#D4D3CC] bg-white px-6 py-10 text-center">
      <Database size={28} weight="regular" className="text-[#52555A]" />
      <h3 className="mt-3 text-sm font-semibold text-[#0E0F11]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[#52555A]">{description}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function LicenseBadge({
  license,
  commercialSafe,
}: {
  license: string;
  commercialSafe: boolean;
}) {
  if (commercialSafe) {
    return (
      <span className="font-mono-telemetry inline-flex items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-2 py-0.5 text-[11px] font-semibold text-[#0D7A5F]">
        <ShieldCheck size={13} weight="bold" />
        {license} · Thương mại OK
      </span>
    );
  }
  return (
    <span className="font-mono-telemetry inline-flex items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#B45309] bg-[#FFFBEB] px-2 py-0.5 text-[11px] font-semibold text-[#B45309]">
      <Warning size={13} weight="bold" />
      {license} · Tham chiếu
    </span>
  );
}

export function RunStatusBadge({ status }: { status: string }) {
  const norm = status.toLowerCase();
  if (norm === "running") {
    return (
      <span className="font-mono-telemetry inline-flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#D92B2B] bg-[#FEF2F2] px-2 py-0.5 text-[11px] font-semibold text-[#D92B2B] uppercase">
        <span className="h-1.5 w-1.5 animate-pulse rounded-[2px] bg-[#D92B2B]" />
        {status}
      </span>
    );
  }
  if (norm === "completed") {
    return (
      <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-2 py-0.5 text-[11px] font-semibold text-[#0D7A5F] uppercase">
        {status}
      </span>
    );
  }
  if (norm === "failed") {
    return (
      <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-[2px] border border-[#D92B2B] bg-white px-2 py-0.5 text-[11px] font-semibold text-[#D92B2B] uppercase">
        {status}
      </span>
    );
  }
  return (
    <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0] px-2 py-0.5 text-[11px] font-semibold text-[#52555A] uppercase">
      {status}
    </span>
  );
}

export function formatUtcShort(isoString: string | null | undefined): string {
  if (!isoString) return "--";
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return isoString;
  return d.toISOString().replace("T", " ").slice(0, 19) + "Z";
}

export function formatNum(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return val.toFixed(digits);
}
