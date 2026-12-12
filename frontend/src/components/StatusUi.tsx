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
    <div className="flex flex-col gap-3 px-6 py-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          {code ? (
            <span className="font-mono-telemetry inline-flex items-center rounded-md border border-[#EAE9E4] bg-[#F7F6F2] px-2 py-0.5 text-[11px] font-medium text-[#6B6A65]">
              {code}
            </span>
          ) : null}
          <h1 className="truncate text-base font-semibold tracking-tight text-[#18181B] sm:text-lg">
            {title}
          </h1>
        </div>
        {subtitle ? (
          <p className="mt-0.5 text-xs text-[#6B6A65]">{subtitle}</p>
        ) : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function SkeletonPanel({ lines = 4 }: { lines?: number }) {
  return (
    <div className="rounded-xl border border-[#EAE9E4] bg-white p-5 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
      <div className="h-4 w-40 animate-pulse rounded-md bg-[#EFECE6]" />
      <div className="mt-4 space-y-2.5">
        {Array.from({ length: lines }).map((_, idx) => (
          <div
            key={idx}
            className="h-3 animate-pulse rounded-md bg-[#F4F3EE]"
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
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#F5C2C0] bg-[#FDECEC] px-4 py-3 text-xs text-[#7A271A]"
    >
      <div className="flex items-center gap-2.5">
        <WarningCircle size={17} weight="fill" className="shrink-0 text-[#B42318]" />
        <span className="font-medium">{message}</span>
      </div>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="cursor-pointer whitespace-nowrap rounded-lg border border-[#F5C2C0] bg-white px-3 py-1 text-xs font-medium text-[#B42318] transition hover:bg-[#FEF6F6] active:scale-[0.98]"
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
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#DFDDD6] bg-white px-6 py-12 text-center">
      <Database size={26} weight="regular" className="text-[#8B8A84]" />
      <h3 className="mt-3 text-sm font-semibold text-[#18181B]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[#6B6A65]">{description}</p>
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
      <span className="font-mono-telemetry inline-flex items-center gap-1 whitespace-nowrap rounded-full border border-[#CBE8DA] bg-[#EDF7F2] px-2.5 py-0.5 text-[11px] font-medium text-[#0F6B50]">
        <ShieldCheck size={12} weight="fill" />
        {license}
      </span>
    );
  }
  return (
    <span className="font-mono-telemetry inline-flex items-center gap-1 whitespace-nowrap rounded-full border border-[#F5DCAC] bg-[#FEF6E7] px-2.5 py-0.5 text-[11px] font-medium text-[#9A5B13]">
      <Warning size={12} weight="fill" />
      {license}
    </span>
  );
}

export function RunStatusBadge({ status }: { status: string }) {
  const norm = status.toLowerCase();
  if (norm === "running") {
    return (
      <span className="font-mono-telemetry inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-[#CBE8DA] bg-[#EDF7F2] px-2.5 py-0.5 text-[11px] font-medium text-[#0F6B50]">
        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#10B981]" />
        Đang chạy
      </span>
    );
  }
  if (norm === "completed") {
    return (
      <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-full border border-[#EAE9E4] bg-[#F7F6F2] px-2.5 py-0.5 text-[11px] font-medium text-[#3F3F46]">
        Hoàn tất
      </span>
    );
  }
  if (norm === "failed") {
    return (
      <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-full border border-[#F5C2C0] bg-[#FDECEC] px-2.5 py-0.5 text-[11px] font-medium text-[#B42318]">
        Lỗi
      </span>
    );
  }
  return (
    <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-full border border-[#EAE9E4] bg-[#F7F6F2] px-2.5 py-0.5 text-[11px] font-medium text-[#6B6A65]">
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
