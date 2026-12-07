import { useCallback, useEffect, useState } from "react";
import { MotionConfig, motion } from "motion/react";
import {
  VideoCamera,
  ChartBar,
  Scales,
  HardDrives,
  List,
  X,
} from "@phosphor-icons/react";
import { fetchCameras, fetchHealth } from "./api/client";
import type { CameraRead, HealthCheckResponse } from "./types/api";
import { LiveStationView } from "./components/LiveStationView";
import { AnalyticsView } from "./components/AnalyticsView";
import { BenchmarkExplorerView } from "./components/BenchmarkExplorerView";
import { SystemHealthView } from "./components/SystemHealthView";
import { InlineErrorBanner } from "./components/StatusUi";

type TabId = "live" | "analytics" | "benchmarks" | "system";

const TABS: ReadonlyArray<{
  id: TabId;
  label: string;
  icon: typeof VideoCamera;
}> = [
  { id: "live", label: "Giám Sát & Vạch 2 Cổng", icon: VideoCamera },
  { id: "analytics", label: "Phân Tích Lưu Lượng", icon: ChartBar },
  { id: "benchmarks", label: "Đối Chiếu 4 Mô Hình", icon: Scales },
  { id: "system", label: "Hệ Thống & Worker", icon: HardDrives },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("live");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [health, setHealth] = useState<HealthCheckResponse | null>(null);
  const [cameras, setCameras] = useState<CameraRead[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [loadingInitial, setLoadingInitial] = useState<boolean>(true);
  const [bootError, setBootError] = useState<string | null>(null);

  const loadSystemState = useCallback(async () => {
    try {
      const [h, cams] = await Promise.all([fetchHealth(), fetchCameras()]);
      setHealth(h);
      setCameras(cams);
      setBootError(null);
      setSelectedCameraId((prev) => {
        if (prev && cams.some((c) => c.id === prev)) return prev;
        const preferred = cams.find((c) => c.camera_code === "cam_lane_01_oblique");
        return preferred?.id ?? cams[0]?.id ?? "";
      });
    } catch (err) {
      setBootError(
        err instanceof Error
          ? `Không kết nối được FastAPI Backend (/api/v1/health): ${err.message}`
          : "Không kết nối được FastAPI Backend.",
      );
    } finally {
      setLoadingInitial(false);
    }
  }, []);

  useEffect(() => {
    loadSystemState();
  }, [loadSystemState]);

  const handleTabSelect = (id: TabId) => {
    setActiveTab(id);
    setMobileMenuOpen(false);
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="bg-blueprint-grid flex min-h-[100dvh] flex-col text-[#0E0F11]">
        {/* Single-line Top Navigation Bar (h-16 = 64px) */}
        <header className="sticky top-0 z-30 border-b border-[#D4D3CC] bg-white">
          <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
            {/* Brand */}
            <div className="flex min-w-0 items-center gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[2px] border border-[#0E0F11] bg-[#0E0F11] text-xs font-bold tracking-wider text-white">
                VN6
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="truncate text-sm font-bold tracking-tight text-[#0E0F11]">
                    ITS TOLL TELEMETRY
                  </span>
                </div>
                <p className="font-mono-telemetry truncate text-[10px] text-[#52555A]">
                  VN_TOLL_STATION_01 ·{" "}
                  {health?.cuda_available ? "CUDA READY" : "CPU MODE"}
                </p>
              </div>
            </div>

            {/* Desktop Navigation Tabs */}
            <nav
              aria-label="Điều hướng chính"
              className="hidden items-center gap-1 md:flex"
            >
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => handleTabSelect(tab.id)}
                    className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[2px] border px-3 py-2 text-xs font-semibold transition active:translate-y-[1px] ${
                      isActive
                        ? "border-[#D92B2B] bg-[#D92B2B] text-white"
                        : "border-transparent bg-transparent text-[#52555A] hover:border-[#D4D3CC] hover:bg-[#F4F4F0] hover:text-[#0E0F11]"
                    }`}
                  >
                    <Icon size={15} weight={isActive ? "fill" : "bold"} />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>

            {/* Right Status + Mobile Toggle */}
            <div className="flex items-center gap-2">
              <div className="hidden items-center gap-1.5 rounded-[2px] border border-[#D4D3CC] bg-[#F4F4F0] px-2.5 py-1 xl:flex">
                <span
                  className={`h-2 w-2 rounded-[2px] ${
                    health?.status === "ok" ? "bg-[#0D7A5F]" : "bg-[#D92B2B]"
                  }`}
                />
                <span className="font-mono-telemetry text-[11px] font-semibold text-[#0E0F11]">
                  {health?.status === "ok" ? "API ONLINE" : "OFFLINE"}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setMobileMenuOpen((v) => !v)}
                aria-label="Mở menu điều hướng"
                className="inline-flex cursor-pointer items-center justify-center rounded-[2px] border border-[#D4D3CC] bg-white p-2 text-[#0E0F11] md:hidden"
              >
                {mobileMenuOpen ? <X size={18} weight="bold" /> : <List size={18} weight="bold" />}
              </button>
            </div>
          </div>

          {/* Mobile Drawer */}
          {mobileMenuOpen ? (
            <div className="border-t border-[#D4D3CC] bg-white px-4 py-3 md:hidden">
              <div className="flex flex-col gap-1.5">
                {TABS.map((tab) => {
                  const Icon = tab.icon;
                  const isActive = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => handleTabSelect(tab.id)}
                      className={`inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-[2px] border px-3 py-2.5 text-xs font-semibold ${
                        isActive
                          ? "border-[#D92B2B] bg-[#D92B2B] text-white"
                          : "border-[#D4D3CC] bg-[#F4F4F0] text-[#0E0F11]"
                      }`}
                    >
                      <Icon size={16} weight={isActive ? "fill" : "bold"} />
                      <span>{tab.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : null}
        </header>

        {/* Main Workspace */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6">
          {bootError ? (
            <div className="mb-4">
              <InlineErrorBanner message={bootError} onRetry={loadSystemState} />
            </div>
          ) : null}

          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.16 }}
          >
            {activeTab === "live" ? (
              <LiveStationView
                health={health}
                cameras={cameras}
                selectedCameraId={selectedCameraId}
                onSelectCamera={setSelectedCameraId}
                loadingInitial={loadingInitial}
                onReloadSystem={loadSystemState}
              />
            ) : null}

            {activeTab === "analytics" ? (
              <AnalyticsView
                cameras={cameras}
                selectedCameraId={selectedCameraId}
                onSelectCamera={setSelectedCameraId}
              />
            ) : null}

            {activeTab === "benchmarks" ? <BenchmarkExplorerView /> : null}

            {activeTab === "system" ? (
              <SystemHealthView
                health={health}
                cameras={cameras}
                onReloadSystem={loadSystemState}
              />
            ) : null}
          </motion.div>
        </main>

        {/* Compact Architectural Footer */}
        <footer className="border-t border-[#D4D3CC] bg-white">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-[11px] text-[#52555A] sm:px-6">
            <span className="font-mono-telemetry">
              VN Toll Vehicle Counting · Step 8 Operations & 4-Model Benchmark UI
            </span>
            <span className="font-mono-telemetry">
              Apache-2.0 Core (D-FINE, RF-DETR, RT-DETRv2) · AGPL-3.0 Ref (YOLO26)
            </span>
          </div>
        </footer>
      </div>
    </MotionConfig>
  );
}

export default App;
