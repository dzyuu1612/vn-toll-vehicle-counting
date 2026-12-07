import { useCallback, useEffect, useMemo, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  AreaChart,
  Area,
} from "recharts";
import {
  FileXls,
  FileCsv,
  ChartBar,
  CaretLeft,
  CaretRight,
  Funnel,
} from "@phosphor-icons/react";
import {
  downloadAnalyticsReport,
  fetchAnalyticsSummary,
  fetchEvents,
  fetchJobs,
  fetchTimeseries5m,
} from "../api/client";
import type {
  AnalyticsSummaryResponse,
  CameraRead,
  ModelRunRead,
  PaginatedEventsResponse,
  Timeseries5mRow,
} from "../types/api";
import { VN6_LABELS, VN6_ORDER } from "../types/api";
import {
  EmptyState,
  InlineErrorBanner,
  SectionHeader,
  SkeletonPanel,
  formatUtcShort,
} from "./StatusUi";

interface AnalyticsViewProps {
  cameras: CameraRead[];
  selectedCameraId: string;
  onSelectCamera: (cameraId: string) => void;
}

const PAGE_SIZE = 15;

export function AnalyticsView({
  cameras,
  selectedCameraId,
  onSelectCamera,
}: AnalyticsViewProps) {
  const [filterCameraId, setFilterCameraId] = useState<string>(selectedCameraId || "");
  const [filterRunId, setFilterRunId] = useState<string>("");
  const [runs, setRuns] = useState<ModelRunRead[]>([]);
  const [summary, setSummary] = useState<AnalyticsSummaryResponse | null>(null);
  const [timeseries, setTimeseries] = useState<Timeseries5mRow[]>([]);
  const [eventsPage, setEventsPage] = useState<PaginatedEventsResponse | null>(null);
  const [pageIndex, setPageIndex] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [exportingFormat, setExportingFormat] = useState<"csv" | "xlsx" | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  // Sync initial camera if not set yet
  useEffect(() => {
    if (!filterCameraId && selectedCameraId) {
      setFilterCameraId(selectedCameraId);
    }
  }, [selectedCameraId, filterCameraId]);

  // Load jobs for run dropdown
  useEffect(() => {
    fetchJobs(filterCameraId || undefined, 100)
      .then((list) => {
        setRuns(list);
      })
      .catch(() => {
        setRuns([]);
      });
  }, [filterCameraId]);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = {
      camera_id: filterCameraId || undefined,
      run_id: filterRunId || undefined,
    };
    try {
      const [sumRes, tsRes, evRes] = await Promise.all([
        fetchAnalyticsSummary(params),
        fetchTimeseries5m(params),
        fetchEvents({
          ...params,
          limit: PAGE_SIZE,
          offset: pageIndex * PAGE_SIZE,
        }),
      ]);
      setSummary(sumRes);
      setTimeseries(tsRes);
      setEventsPage(evRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Không thể tải dữ liệu phân tích lưu lượng.",
      );
    } finally {
      setLoading(false);
    }
  }, [filterCameraId, filterRunId, pageIndex]);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const inboundTotal = useMemo(() => {
    if (!summary) return 0;
    return Object.entries(summary.counts_by_direction)
      .filter(([dir]) => dir.includes("inbound"))
      .reduce((acc, [, count]) => acc + count, 0);
  }, [summary]);

  const outboundTotal = useMemo(() => {
    if (!summary) return 0;
    return Object.entries(summary.counts_by_direction)
      .filter(([dir]) => dir.includes("outbound"))
      .reduce((acc, [, count]) => acc + count, 0);
  }, [summary]);

  // Prepare Chart 1: VN-6 Inbound vs Outbound
  const vn6ChartData = useMemo(() => {
    const byDirCls = summary?.counts_by_direction_and_class ?? {};
    return VN6_ORDER.map((clsKey) => {
      let inbound = 0;
      let outbound = 0;
      for (const [dir, clsMap] of Object.entries(byDirCls)) {
        const val = clsMap[clsKey] ?? 0;
        if (dir.includes("outbound")) {
          outbound += val;
        } else {
          inbound += val;
        }
      }
      return {
        name: VN6_LABELS[clsKey] ?? clsKey,
        inbound,
        outbound,
      };
    });
  }, [summary]);

  // Prepare Chart 2: 5-min Timeseries aggregated by bucket_start_utc
  const timeseriesChartData = useMemo(() => {
    const buckets = new Map<
      string,
      { bucket: string; inbound: number; outbound: number; total: number }
    >();
    for (const row of timeseries) {
      const label = row.bucket_start_utc.slice(11, 16) + "Z";
      const existing = buckets.get(row.bucket_start_utc) ?? {
        bucket: label,
        inbound: 0,
        outbound: 0,
        total: 0,
      };
      if (row.direction.includes("outbound")) {
        existing.outbound += row.vehicle_count;
      } else {
        existing.inbound += row.vehicle_count;
      }
      existing.total += row.vehicle_count;
      buckets.set(row.bucket_start_utc, existing);
    }
    return Array.from(buckets.entries())
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([, val]) => val);
  }, [timeseries]);

  const exportParams = {
    camera_id: filterCameraId || undefined,
    run_id: filterRunId || undefined,
  };

  const handleDownloadExport = async (format: "csv" | "xlsx") => {
    setExportingFormat(format);
    setExportError(null);
    try {
      await downloadAnalyticsReport(format, exportParams);
    } catch (err) {
      setExportError(
        err instanceof Error
          ? err.message
          : `Không thể xuất báo cáo định dạng ${format.toUpperCase()}.`,
      );
    } finally {
      setExportingFormat(null);
    }
  };

  const totalEvents = eventsPage?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(totalEvents / PAGE_SIZE));

  return (
    <div className="space-y-4">
      {/* Header + Filter Bar */}
      <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
        <SectionHeader
          title="Phân Tích Lưu Lượng & Xuất Báo Cáo Trạm Thu Phí"
          subtitle="Thống kê 6 nhóm phương tiện Việt Nam theo hướng, cửa sổ 5 phút Stream PTS / UTC và nhật ký sự kiện."
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={exportingFormat !== null}
                onClick={() => handleDownloadExport("xlsx")}
                className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#0D7A5F] bg-[#0D7A5F] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#09614B] disabled:cursor-not-allowed disabled:opacity-60 active:translate-y-[1px]"
              >
                <FileXls size={15} weight="bold" />
                {exportingFormat === "xlsx" ? "Đang xuất Excel..." : "Xuất Excel (.xlsx)"}
              </button>
              <button
                type="button"
                disabled={exportingFormat !== null}
                onClick={() => handleDownloadExport("csv")}
                className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#0E0F11] bg-white px-3 py-1.5 text-xs font-semibold text-[#0E0F11] transition hover:bg-[#0E0F11] hover:text-white disabled:cursor-not-allowed disabled:opacity-60 active:translate-y-[1px]"
              >
                <FileCsv size={15} weight="bold" />
                {exportingFormat === "csv" ? "Đang xuất CSV..." : "Xuất CSV (Sheets)"}
              </button>
            </div>
          }
        />

        {/* Filter Bar */}
        <div className="grid grid-cols-1 gap-3 bg-[#F4F4F0]/60 px-5 py-3.5 sm:grid-cols-3">
          <div>
            <label
              htmlFor="analytics-camera-filter"
              className="mb-1 flex items-center gap-1 text-xs font-semibold text-[#0E0F11]"
            >
              <Funnel size={12} weight="bold" />
              Lọc theo Camera
            </label>
            <select
              id="analytics-camera-filter"
              value={filterCameraId}
              onChange={(e) => {
                const next = e.target.value;
                setFilterCameraId(next);
                setFilterRunId("");
                if (next) onSelectCamera(next);
                setPageIndex(0);
              }}
              className="w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-medium text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
            >
              <option value="">Tất cả Camera</option>
              {cameras.map((cam) => (
                <option key={cam.id} value={cam.id}>
                  {cam.camera_code} · {cam.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="analytics-run-filter"
              className="mb-1 block text-xs font-semibold text-[#0E0F11]"
            >
              Lọc theo Phiên chạy (ModelRun)
            </label>
            <select
              id="analytics-run-filter"
              value={filterRunId}
              onChange={(e) => {
                setFilterRunId(e.target.value);
                setPageIndex(0);
              }}
              className="font-mono-telemetry w-full rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-medium text-[#0E0F11] focus:border-[#0E0F11] focus:outline-none"
            >
              <option value="">Tất cả phiên chạy</option>
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.model_key}/{r.variant} · {r.status} · {r.id.slice(0, 8)}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-end">
            <button
              type="button"
              onClick={loadAnalytics}
              className="w-full cursor-pointer whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-white px-3 py-2 text-xs font-semibold text-[#0E0F11] transition hover:border-[#0E0F11] active:translate-y-[1px] sm:w-auto"
            >
              Làm mới số liệu
            </button>
          </div>
        </div>
      </div>

      {exportError ? <InlineErrorBanner message={exportError} /> : null}
      {error ? <InlineErrorBanner message={error} onRetry={loadAnalytics} /> : null}

      {loading ? (
        <div className="space-y-4">
          <SkeletonPanel lines={3} />
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <SkeletonPanel lines={7} />
            <SkeletonPanel lines={7} />
          </div>
        </div>
      ) : (
        <>
          {/* 4 Crisp KPI Tiles */}
          <div className="grid grid-cols-2 gap-px rounded-[2px] border border-[#D4D3CC] bg-[#D4D3CC] lg:grid-cols-4">
            <div className="bg-white p-4">
              <span className="block text-[11px] font-semibold text-[#52555A] uppercase">
                Tổng lượt xe
              </span>
              <span className="font-mono-telemetry mt-1 block text-2xl font-bold text-[#0E0F11]">
                {summary?.total_count ?? 0}
              </span>
              <span className="font-mono-telemetry mt-1 block text-[11px] text-[#52555A]">
                VN-6 Traffic Total
              </span>
            </div>

            <div className="bg-white p-4">
              <span className="block text-[11px] font-semibold text-[#0D7A5F] uppercase">
                Chiều vào (Inbound)
              </span>
              <span className="font-mono-telemetry mt-1 block text-2xl font-bold text-[#0D7A5F]">
                {inboundTotal}
              </span>
              <span className="font-mono-telemetry mt-1 block text-[11px] text-[#52555A]">
                Entry -&gt; Exit Gate
              </span>
            </div>

            <div className="bg-white p-4">
              <span className="block text-[11px] font-semibold text-[#B45309] uppercase">
                Chiều ra (Outbound)
              </span>
              <span className="font-mono-telemetry mt-1 block text-2xl font-bold text-[#B45309]">
                {outboundTotal}
              </span>
              <span className="font-mono-telemetry mt-1 block text-[11px] text-[#52555A]">
                Exit -&gt; Entry Gate
              </span>
            </div>

            <div className="bg-white p-4">
              <span className="block text-[11px] font-semibold text-[#52555A] uppercase">
                Độ tin cậy TB
              </span>
              <span className="font-mono-telemetry mt-1 block text-2xl font-bold text-[#0E0F11]">
                {summary ? `${(summary.avg_confidence * 100).toFixed(1)}%` : "0.0%"}
              </span>
              <span className="font-mono-telemetry mt-1 block text-[11px] text-[#52555A]">
                Mean Detection Conf
              </span>
            </div>
          </div>

          {/* 2 Side-by-Side Recharts */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Chart 1: 6-Class VN Distribution */}
            <div className="rounded-[2px] border border-[#D4D3CC] bg-white p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#D4D3CC] pb-2.5">
                <div className="flex items-center gap-2">
                  <ChartBar size={16} weight="bold" className="text-[#D92B2B]" />
                  <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                    Phân bố 6 nhóm phương tiện VN
                  </h2>
                </div>
                <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                  Inbound vs Outbound
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={vn6ChartData}
                    margin={{ top: 10, right: 12, left: -10, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E4DD" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#0E0F11", fontSize: 11 }}
                      axisLine={{ stroke: "#D4D3CC" }}
                    />
                    <YAxis
                      allowDecimals={false}
                      tick={{ fill: "#52555A", fontSize: 11 }}
                      axisLine={{ stroke: "#D4D3CC" }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#FFFFFF",
                        borderColor: "#D4D3CC",
                        borderRadius: "2px",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar
                      dataKey="inbound"
                      name="Chiều vào"
                      stackId="dir"
                      fill="#0D7A5F"
                      radius={[0, 0, 0, 0]}
                    />
                    <Bar
                      dataKey="outbound"
                      name="Chiều ra"
                      stackId="dir"
                      fill="#B45309"
                      radius={[2, 2, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 2: 5-Minute Stream PTS / UTC Timeseries */}
            <div className="rounded-[2px] border border-[#D4D3CC] bg-white p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#D4D3CC] pb-2.5">
                <div className="flex items-center gap-2">
                  <ChartBar size={16} weight="bold" className="text-[#0D7A5F]" />
                  <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                    Lưu lượng theo cửa sổ 5 phút (Stream PTS / UTC)
                  </h2>
                </div>
                <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                  CountAggregate5m
                </span>
              </div>
              {timeseriesChartData.length === 0 ? (
                <div className="flex h-72 items-center justify-center text-xs text-[#52555A]">
                  Chưa có dữ liệu chuỗi 5 phút cho bộ lọc hiện tại.
                </div>
              ) : (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart
                      data={timeseriesChartData}
                      margin={{ top: 10, right: 12, left: -10, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5E4DD" />
                      <XAxis
                        dataKey="bucket"
                        tick={{ fill: "#0E0F11", fontSize: 11 }}
                        axisLine={{ stroke: "#D4D3CC" }}
                      />
                      <YAxis
                        allowDecimals={false}
                        tick={{ fill: "#52555A", fontSize: 11 }}
                        axisLine={{ stroke: "#D4D3CC" }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#FFFFFF",
                          borderColor: "#D4D3CC",
                          borderRadius: "2px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Area
                        type="monotone"
                        dataKey="inbound"
                        name="Chiều vào"
                        stroke="#0D7A5F"
                        fill="#0D7A5F"
                        fillOpacity={0.2}
                        strokeWidth={2}
                      />
                      <Area
                        type="monotone"
                        dataKey="outbound"
                        name="Chiều ra"
                        stroke="#B45309"
                        fill="#B45309"
                        fillOpacity={0.2}
                        strokeWidth={2}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          {/* Paginated Crossing Events Table */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D4D3CC] px-4 py-3">
              <div>
                <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                  Bảng Sự Kiện Cắt Vạch (CrossingEvent)
                </h2>
                <p className="font-mono-telemetry text-[11px] text-[#52555A]">
                  Tổng số {totalEvents} sự kiện · Trang {pageIndex + 1} / {totalPages}
                </p>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={pageIndex === 0}
                  onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
                  className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-white px-2.5 py-1 text-xs font-semibold text-[#0E0F11] disabled:cursor-not-allowed disabled:opacity-40 active:translate-y-[1px]"
                >
                  <CaretLeft size={13} weight="bold" />
                  Trước
                </button>
                <button
                  type="button"
                  disabled={pageIndex + 1 >= totalPages}
                  onClick={() => setPageIndex((p) => p + 1)}
                  className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-white px-2.5 py-1 text-xs font-semibold text-[#0E0F11] disabled:cursor-not-allowed disabled:opacity-40 active:translate-y-[1px]"
                >
                  Sau
                  <CaretRight size={13} weight="bold" />
                </button>
              </div>
            </div>

            {eventsPage && eventsPage.items.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#D4D3CC] bg-[#F4F4F0] text-[11px] font-semibold text-[#52555A] uppercase">
                      <th className="px-3 py-2.5">Thời gian UTC</th>
                      <th className="px-3 py-2.5">Track ID</th>
                      <th className="px-3 py-2.5">Nhóm VN-6</th>
                      <th className="px-3 py-2.5">Hướng</th>
                      <th className="px-3 py-2.5 text-right">Độ tin cậy</th>
                      <th className="px-3 py-2.5 text-right">Dwell (ms)</th>
                      <th className="px-3 py-2.5 text-right">PTS (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#D4D3CC]">
                    {eventsPage.items.map((ev) => (
                      <tr key={ev.id} className="hover:bg-[#F4F4F0]/60">
                        <td className="font-mono-telemetry px-3 py-2 text-[#52555A]">
                          {formatUtcShort(ev.crossed_at)}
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
                            {ev.direction}
                          </span>
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right font-medium text-[#0E0F11]">
                          {(ev.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right text-[#52555A]">
                          {ev.dwell_ms.toFixed(1)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2 text-right text-[#52555A]">
                          {ev.pts_ms.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-6">
                <EmptyState
                  title="Chưa có sự kiện cắt vạch"
                  description="Chưa ghi nhận xe đi qua cả 2 cổng Entry và Exit trong bộ lọc đã chọn."
                />
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
