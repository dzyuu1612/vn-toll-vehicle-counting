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
} from "recharts";
import { Scales, Cpu, ChartBar, Trophy, ArrowsClockwise } from "@phosphor-icons/react";
import { fetchBenchmarkStep5, fetchBenchmarkStep6 } from "../api/client";
import type {
  Step5BenchmarkResponse,
  Step6BenchmarkResponse,
} from "../types/api";
import { RECIPE_LABELS } from "../types/api";
import {
  EmptyState,
  InlineErrorBanner,
  LicenseBadge,
  SectionHeader,
  SkeletonPanel,
  formatNum,
  formatUtcShort,
} from "./StatusUi";

export function BenchmarkExplorerView() {
  const [step5, setStep5] = useState<Step5BenchmarkResponse | null>(null);
  const [step6, setStep6] = useState<Step6BenchmarkResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadBenchmarks = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [s5, s6] = await Promise.all([
        fetchBenchmarkStep5(),
        fetchBenchmarkStep6(),
      ]);
      setStep5(s5);
      setStep6(s6);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Không thể tải dữ liệu đối chiếu benchmark Step 5 và Step 6.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadBenchmarks();
  }, [loadBenchmarks]);

  const fpsChartData = useMemo(() => {
    if (!step6) return [];
    return step6.models.map((m) => ({
      name: m.display_name,
      gpu_fps: m.runtime.gpu_fps ?? 0,
      cpu_openvino_fps: m.runtime.cpu_openvino_fps ?? 0,
      cpu_ort_fps: m.runtime.cpu_ort_fps ?? 0,
    }));
  }, [step6]);

  const sizeAndScoreChartData = useMemo(() => {
    if (!step6) return [];
    const scoreMap = new Map(step6.scorecard.map((s) => [s.model_key, s]));
    return step6.models.map((m) => {
      const sc = scoreMap.get(m.model_key);
      return {
        name: m.display_name,
        total_score: sc?.total_score ?? 0,
        onnx_size_mb: m.runtime.onnx_size_mb ?? 0,
        params_m: m.runtime.params_m ?? 0,
      };
    });
  }, [step6]);

  const scorecardByKey = useMemo(() => {
    if (!step6) return new Map();
    return new Map(step6.scorecard.map((s) => [s.model_key, s]));
  }, [step6]);

  return (
    <div className="space-y-4">
      <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
        <SectionHeader
          title="Đối Chiếu 4 Mô Hình & Bảng Điểm Thương Mại (Step 5 + Step 6)"
          subtitle="So sánh công bằng cùng ngưỡng vận hành giữa 3 mô hình Apache-2.0 thương mại và mốc tham chiếu YOLO26 (AGPL-3.0)."
          actions={
            <div className="flex flex-wrap items-center gap-2">
              {step6 ? (
                step6.evaluation_mode === "GOLDEN_REAL" ? (
                  <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-2.5 py-1 text-[11px] font-bold text-[#0D7A5F] uppercase">
                    {step6.weights_mode === "finetuned_vn6"
                      ? "GOLDEN REAL · TRỌNG SỐ VN-6 FINE-TUNED"
                      : "GOLDEN REAL"}
                    {" · "}
                    {step6.variant}@{step6.imgsz}
                  </span>
                ) : (
                  <span className="font-mono-telemetry inline-flex items-center whitespace-nowrap rounded-[2px] border border-[#0E0F11] bg-[#F4F4F0] px-2.5 py-1 text-[11px] font-bold text-[#0E0F11] uppercase">
                    MODE: {step6.evaluation_mode} · {step6.variant}@{step6.imgsz}
                  </span>
                )
              ) : null}
              <button
                type="button"
                onClick={loadBenchmarks}
                className="inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-white px-2.5 py-1 text-xs font-semibold text-[#0E0F11] hover:border-[#0E0F11] active:translate-y-[1px]"
              >
                <ArrowsClockwise size={14} weight="bold" />
                Làm mới
              </button>
            </div>
          }
        />
      </div>

      {/* Commercial Legal Advisory Banner */}
      <div className="grid grid-cols-1 gap-px rounded-[2px] border border-[#D4D3CC] bg-[#D4D3CC] lg:grid-cols-2">
        <div className="bg-[#ECFDF5] p-4">
          <div className="flex items-center gap-2 text-xs font-bold text-[#0D7A5F] uppercase">
            <Scales size={16} weight="bold" />
            <span>Nhóm Thương Mại An Toàn (Apache-2.0 · 100% Free Commercial)</span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[#0E0F11]">
            <strong>D-FINE, RF-DETR, RT-DETRv2</strong> phát hành dưới giấy phép{" "}
            <span className="font-mono-telemetry font-bold">Apache-2.0</span>. Đóng gói sản phẩm thương mại tại trạm thu phí, triển khai On-Premise hoặc Cloud không cần mở mã nguồn và không phát sinh phí bản quyền.
          </p>
        </div>
        <div className="bg-[#FFFBEB] p-4">
          <div className="flex items-center gap-2 text-xs font-bold text-[#B45309] uppercase">
            <Scales size={16} weight="bold" />
            <span>Mốc Tham Chiếu Tốc Độ (YOLO26 · AGPL-3.0 Warning)</span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[#0E0F11]">
            <strong>YOLO26 (Ultralytics)</strong> đạt tốc độ rất cao làm mốc chuẩn tham chiếu, nhưng mang giấy phép{" "}
            <span className="font-mono-telemetry font-bold">AGPL-3.0</span>: triển khai thương mại đóng mã nguồn bắt buộc mua Enterprise License thương mại.
          </p>
        </div>
      </div>

      {error ? <InlineErrorBanner message={error} onRetry={loadBenchmarks} /> : null}

      {loading ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <SkeletonPanel lines={7} />
            <SkeletonPanel lines={7} />
          </div>
          <SkeletonPanel lines={8} />
        </div>
      ) : !step6 || !step5 ? (
        <EmptyState
          title="Chưa có dữ liệu báo cáo Step 5 / Step 6"
          description="Kiểm tra sự tồn tại của reports/step5_training_summary.json và reports/step6_benchmark_results.json."
        />
      ) : (
        <>
          {/* 2 Recharts Comparison Charts */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Chart 1: Hardware FPS */}
            <div className="rounded-[2px] border border-[#D4D3CC] bg-white p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#D4D3CC] pb-2.5">
                <div className="flex items-center gap-2">
                  <Cpu size={16} weight="bold" className="text-[#D92B2B]" />
                  <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                    Tốc độ phần cứng thật (FPS, Batch=1)
                  </h2>
                </div>
                <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                  RTX 5060 vs OpenVINO vs ORT
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={fpsChartData}
                    margin={{ top: 10, right: 12, left: -10, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E4DD" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#0E0F11", fontSize: 11 }}
                      axisLine={{ stroke: "#D4D3CC" }}
                    />
                    <YAxis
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
                      dataKey="gpu_fps"
                      name="GPU PyTorch (RTX 5060)"
                      fill="#D92B2B"
                      radius={[2, 2, 0, 0]}
                    />
                    <Bar
                      dataKey="cpu_openvino_fps"
                      name="CPU OpenVINO (i7)"
                      fill="#0D7A5F"
                      radius={[2, 2, 0, 0]}
                    />
                    <Bar
                      dataKey="cpu_ort_fps"
                      name="CPU ONNX Runtime"
                      fill="#52555A"
                      radius={[2, 2, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 2: Model Size & Commercial Scorecard */}
            <div className="rounded-[2px] border border-[#D4D3CC] bg-white p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#D4D3CC] pb-2.5">
                <div className="flex items-center gap-2">
                  <ChartBar size={16} weight="bold" className="text-[#0D7A5F]" />
                  <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                    Kích thước mô hình & Bảng điểm thương mại (Thang 100)
                  </h2>
                </div>
                <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                  Score /100 · ONNX MB · Params M
                </span>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={sizeAndScoreChartData}
                    margin={{ top: 10, right: 12, left: -10, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E4DD" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#0E0F11", fontSize: 11 }}
                      axisLine={{ stroke: "#D4D3CC" }}
                    />
                    <YAxis
                      yAxisId="left"
                      domain={[0, 100]}
                      tick={{ fill: "#52555A", fontSize: 11 }}
                      axisLine={{ stroke: "#D4D3CC" }}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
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
                      yAxisId="left"
                      dataKey="total_score"
                      name="Điểm tổng hợp (/100)"
                      fill="#0D7A5F"
                      radius={[2, 2, 0, 0]}
                    />
                    <Bar
                      yAxisId="right"
                      dataKey="onnx_size_mb"
                      name="ONNX (MB)"
                      fill="#0E0F11"
                      radius={[2, 2, 0, 0]}
                    />
                    <Bar
                      yAxisId="right"
                      dataKey="params_m"
                      name="Params (M)"
                      fill="#B45309"
                      radius={[2, 2, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Table (a): Step 6 Hardware & 3-Tier Metrics + Scorecard */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D4D3CC] px-4 py-3">
              <div className="flex items-center gap-2">
                <Trophy size={16} weight="bold" className="text-[#D92B2B]" />
                <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                  Ma Trận Step 6: Phần Cứng Thực Tế · 3 Tầng Đánh Giá · Commercial Scorecard
                </h2>
              </div>
              <div className="flex items-center gap-2">
                {step6.evaluation_mode === "GOLDEN_REAL" ? (
                  <span className="font-mono-telemetry rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-2 py-0.5 text-[11px] font-bold text-[#0D7A5F]">
                    {step6.weights_mode === "finetuned_vn6"
                      ? "GOLDEN REAL · TRỌNG SỐ VN-6 FINE-TUNED"
                      : "GOLDEN REAL"}
                  </span>
                ) : (
                  <span className="font-mono-telemetry rounded-[2px] border border-[#B45309] bg-[#FFFBEB] px-2 py-0.5 text-[11px] font-semibold text-[#B45309]">
                    evaluation_mode: {step6.evaluation_mode}
                  </span>
                )}
                <span className="font-mono-telemetry text-[11px] text-[#52555A]">
                  conf={step6.operating_conf} · {formatUtcShort(step6.generated_at_utc)}
                </span>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#D4D3CC] bg-[#F4F4F0] text-[11px] font-semibold text-[#52555A] uppercase">
                    <th className="px-3 py-2.5">Mô hình</th>
                    <th className="px-3 py-2.5">Giấy phép</th>
                    <th className="px-3 py-2.5 text-right">Params (M)</th>
                    <th className="px-3 py-2.5 text-right">ONNX (MB)</th>
                    <th className="px-3 py-2.5 text-right">GPU FPS</th>
                    <th className="px-3 py-2.5 text-right">OpenVINO FPS</th>
                    <th className="px-3 py-2.5 text-right">ORT FPS</th>
                    <th className="px-3 py-2.5 text-right">VRAM (MB)</th>
                    <th className="px-3 py-2.5 text-right">Tier A mAP50 / F1</th>
                    <th className="px-3 py-2.5 text-right">Tier B HOTA</th>
                    <th className="px-3 py-2.5 text-right">Tier C Count Acc</th>
                    <th className="px-3 py-2.5 text-right">Điểm (/100)</th>
                    <th className="px-3 py-2.5">Khuyến nghị</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D3CC]">
                  {step6.models.map((m) => {
                    const sc = scorecardByKey.get(m.model_key);
                    return (
                      <tr key={m.model_key} className="hover:bg-[#F4F4F0]/60">
                        <td className="px-3 py-2.5 font-bold text-[#0E0F11]">
                          <div>{m.display_name}</div>
                          <div className="font-mono-telemetry text-[10px] font-normal text-[#52555A]">
                            {m.family}
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          <LicenseBadge
                            license={m.license}
                            commercialSafe={m.commercial_safe}
                          />
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right">
                          {formatNum(m.runtime.params_m, 2)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right">
                          {formatNum(m.runtime.onnx_size_mb, 1)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right font-bold text-[#D92B2B]">
                          {formatNum(m.runtime.gpu_fps, 2)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right font-semibold text-[#0D7A5F]">
                          {formatNum(m.runtime.cpu_openvino_fps, 2)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right text-[#52555A]">
                          {formatNum(m.runtime.cpu_ort_fps, 2)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right">
                          {formatNum(m.runtime.peak_vram_mb, 1)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right">
                          {formatNum(m.tier_a_detection.map_50, 3)} /{" "}
                          {formatNum(m.tier_a_detection.f1, 3)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right">
                          {formatNum(m.tier_b_mot.hota, 3)}
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right font-semibold text-[#0D7A5F]">
                          {formatNum(m.tier_c_counting.counting_accuracy_pct, 1)}%
                        </td>
                        <td className="font-mono-telemetry px-3 py-2.5 text-right font-bold text-[#0E0F11]">
                          {sc ? formatNum(sc.total_score, 2) : "--"}
                        </td>
                        <td className="px-3 py-2.5 text-xs font-medium text-[#0E0F11]">
                          {sc?.recommendation_tier ?? "--"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Table (b): Step 5 4 Models x 3 Recipes */}
          <div className="rounded-[2px] border border-[#D4D3CC] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D4D3CC] px-4 py-3">
              <div>
                <h2 className="text-xs font-bold text-[#0E0F11] uppercase">
                  Ma Trận Step 5: 4 Mô Hình x 3 Cách Train (Cách 1 / Cách 2 / Cách 3)
                </h2>
                <p className="font-mono-telemetry text-[11px] text-[#52555A]">
                  Đã quét {step5.analyzed_runs} / {step5.total_runs_scanned} runs · Hardware:{" "}
                  {step5.hardware_profiles_covered.join(", ")}
                </p>
              </div>
              {step5.best_commercial_apache2 ? (
                <span className="font-mono-telemetry rounded-[2px] border border-[#0D7A5F] bg-[#ECFDF5] px-2.5 py-1 text-[11px] font-semibold text-[#0D7A5F]">
                  Best Apache-2.0: {step5.best_commercial_apache2.display_name} (
                  {step5.best_commercial_apache2.recipe_id})
                </span>
              ) : null}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#D4D3CC] bg-[#F4F4F0] text-[11px] font-semibold text-[#52555A] uppercase">
                    <th className="px-3 py-2.5">Mô hình</th>
                    <th className="px-3 py-2.5">Giấy phép</th>
                    <th className="px-3 py-2.5">Cách Train (Recipe)</th>
                    <th className="px-3 py-2.5 text-right">Seeds (Runs)</th>
                    <th className="px-3 py-2.5 text-right">Ngưỡng Conf Tối Ưu</th>
                    <th className="px-3 py-2.5 text-right">Thời Gian Train (s)</th>
                    <th className="px-3 py-2.5 text-right">Peak VRAM (MB)</th>
                    <th className="px-3 py-2.5 text-right">Mean Best F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D3CC]">
                  {step5.aggregated_leaderboard.map((row) => (
                    <tr
                      key={`${row.model_key}-${row.recipe_id}`}
                      className="hover:bg-[#F4F4F0]/60"
                    >
                      <td className="px-3 py-2.5 font-bold text-[#0E0F11]">
                        {row.display_name}
                      </td>
                      <td className="px-3 py-2.5">
                        <LicenseBadge
                          license={row.license}
                          commercialSafe={row.commercial_safe}
                        />
                      </td>
                      <td className="px-3 py-2.5 font-medium text-[#0E0F11]">
                        {RECIPE_LABELS[row.recipe_id] ?? row.recipe_id}
                      </td>
                      <td className="font-mono-telemetry px-3 py-2.5 text-right">
                        {row.num_runs}
                      </td>
                      <td className="font-mono-telemetry px-3 py-2.5 text-right font-semibold text-[#0E0F11]">
                        {formatNum(row.mean_best_conf, 2)}
                      </td>
                      <td className="font-mono-telemetry px-3 py-2.5 text-right">
                        {formatNum(row.mean_train_time_s, 2)}s
                      </td>
                      <td className="font-mono-telemetry px-3 py-2.5 text-right font-semibold text-[#D92B2B]">
                        {formatNum(row.mean_peak_vram_mb, 1)}
                      </td>
                      <td className="font-mono-telemetry px-3 py-2.5 text-right text-[#52555A]">
                        {formatNum(row.mean_best_f1, 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
