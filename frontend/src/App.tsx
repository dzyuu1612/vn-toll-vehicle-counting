import { useCallback, useEffect, useState } from "react";
import { MotionConfig, motion } from "motion/react";
import {
  VideoCamera,
  ChartBar,
  Scales,
  HardDrives,
  List,
  X,
  SignOut,
  LockKey,
  UserCircle,
} from "@phosphor-icons/react";
import {
  ApiError,
  fetchCameras,
  fetchCurrentUser,
  fetchHealth,
  loginUser,
  logoutUser,
  setOnUnauthorized,
  setStoredAccessToken,
} from "./api/client";
import type { AuthUserRead, CameraRead, HealthCheckResponse } from "./types/api";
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
  const [authUser, setAuthUser] = useState<AuthUserRead | null>(null);
  const [cameras, setCameras] = useState<CameraRead[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [loadingInitial, setLoadingInitial] = useState<boolean>(true);
  const [bootError, setBootError] = useState<string | null>(null);

  // Login Form State (shown only when health.auth_enabled === true and unauthenticated)
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loggingIn, setLoggingIn] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);

  useEffect(() => {
    setOnUnauthorized(() => {
      setStoredAccessToken(null);
      setAuthUser(null);
    });
    return () => setOnUnauthorized(null);
  }, []);

  const loadProtectedWorkspace = useCallback(async () => {
    const cams = await fetchCameras();
    setCameras(cams);
    setSelectedCameraId((prev) => {
      if (prev && cams.some((c) => c.id === prev)) return prev;
      const preferred = cams.find((c) => c.camera_code === "cam_lane_01_oblique");
      return preferred?.id ?? cams[0]?.id ?? "";
    });
  }, []);

  const loadSystemState = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setBootError(null);

      if (h.auth_enabled) {
        try {
          const me = await fetchCurrentUser();
          setAuthUser(me);
          await loadProtectedWorkspace();
        } catch (authErr) {
          if (authErr instanceof ApiError && authErr.status === 401) {
            setAuthUser(null);
            setCameras([]);
            return;
          }
          throw authErr;
        }
      } else {
        setAuthUser(null);
        await loadProtectedWorkspace();
      }
    } catch (err) {
      setBootError(
        err instanceof Error
          ? `Không kết nối được FastAPI Backend (/api/v1/health): ${err.message}`
          : "Không kết nối được FastAPI Backend.",
      );
    } finally {
      setLoadingInitial(false);
    }
  }, [loadProtectedWorkspace]);

  useEffect(() => {
    loadSystemState();
  }, [loadSystemState]);

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoggingIn(true);
    setLoginError(null);
    try {
      const res = await loginUser(loginUsername.trim(), loginPassword);
      setAuthUser(res.user);
      setLoginPassword("");
      await loadProtectedWorkspace();
      setBootError(null);
    } catch (err) {
      setLoginError(
        err instanceof Error
          ? err.message
          : "Đăng nhập thất bại. Vui lòng kiểm tra tài khoản và mật khẩu.",
      );
    } finally {
      setLoggingIn(false);
    }
  };

  const handleLogout = async () => {
    await logoutUser();
    setAuthUser(null);
    setCameras([]);
    setSelectedCameraId("");
    setMobileMenuOpen(false);
    setLoginError(null);
  };

  const handleTabSelect = (id: TabId) => {
    setActiveTab(id);
    setMobileMenuOpen(false);
  };

  const authGateActive = Boolean(health?.auth_enabled && !authUser);

  if (authGateActive) {
    return (
      <MotionConfig reducedMotion="user">
        <div className="bg-blueprint-grid flex min-h-[100dvh] flex-col items-center justify-center bg-[#F4F3EF] px-4 py-8 text-[#141413]">
          <div className="w-full max-w-md rounded-[2px] border border-[#D6D4CE] bg-[#FAFAF8]">
            <div className="border-b border-[#D6D4CE] bg-white px-6 py-5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-telemetry inline-flex items-center gap-1.5 rounded-[2px] border border-[#D6D4CE] bg-[#F4F3EF] px-2 py-0.5 text-[11px] font-semibold tracking-wider text-[#141413]">
                  VN_TOLL_STATION_01
                </span>
                <span className="font-mono-telemetry inline-flex items-center gap-1 rounded-[2px] border border-[#0F766E] bg-[#ECFDF5] px-2 py-0.5 text-[11px] font-semibold text-[#0F766E]">
                  <LockKey size={12} weight="bold" />
                  RBAC PROTECTED
                </span>
              </div>
              <h1 className="mt-3 text-lg font-bold tracking-tight text-[#141413]">
                Hệ Thống Đếm Phương Tiện Trạm Thu Phí
              </h1>
              <p className="mt-1 text-xs text-[#52555A]">
                Đăng nhập phiên vận hành để truy cập telemetry camera, hiệu chuẩn vạch 2 cổng và báo cáo lưu lượng VN-6.
              </p>
            </div>

            <form onSubmit={handleLoginSubmit} className="space-y-4 p-6">
              {loginError ? (
                <div
                  role="alert"
                  className="rounded-[2px] border border-[#B91C1C] bg-[#FEF2F2] px-3.5 py-2.5 text-xs font-medium text-[#B91C1C]"
                >
                  {loginError}
                </div>
              ) : null}

              <div>
                <label
                  htmlFor="login-username"
                  className="mb-1.5 block text-xs font-semibold text-[#141413]"
                >
                  Tên đăng nhập
                </label>
                <input
                  id="login-username"
                  type="text"
                  required
                  autoComplete="username"
                  value={loginUsername}
                  onChange={(e) => setLoginUsername(e.target.value)}
                  placeholder="admin"
                  className="font-mono-telemetry w-full rounded-[2px] border border-[#D6D4CE] bg-white px-3 py-2 text-xs text-[#141413] focus:border-[#0F766E] focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="login-password"
                  className="mb-1.5 block text-xs font-semibold text-[#141413]"
                >
                  Mật khẩu
                </label>
                <input
                  id="login-password"
                  type="password"
                  required
                  autoComplete="current-password"
                  value={loginPassword}
                  onChange={(e) => setLoginPassword(e.target.value)}
                  placeholder="••••••••••••"
                  className="font-mono-telemetry w-full rounded-[2px] border border-[#D6D4CE] bg-white px-3 py-2 text-xs text-[#141413] focus:border-[#0F766E] focus:outline-none"
                />
              </div>

              <button
                type="submit"
                disabled={loggingIn}
                className="w-full cursor-pointer rounded-[2px] border border-[#0F766E] bg-[#0F766E] px-4 py-2.5 text-xs font-bold tracking-wide text-white transition hover:bg-[#0D5E57] disabled:cursor-not-allowed disabled:opacity-60 active:translate-y-[1px]"
              >
                {loggingIn ? "Đang xác thực..." : "Đăng nhập hệ thống"}
              </button>

              <div className="border-t border-[#D6D4CE] pt-3">
                <p className="font-mono-telemetry text-[11px] text-[#52555A]">
                  Vai trò phân quyền: admin / operator / auditor
                </p>
              </div>
            </form>
          </div>
        </div>
      </MotionConfig>
    );
  }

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

            {/* Right Status + User Badge + Mobile Toggle */}
            <div className="flex items-center gap-2">
              {health?.auth_enabled && authUser ? (
                <div className="hidden items-center gap-2 sm:flex">
                  <div className="inline-flex items-center gap-1.5 rounded-[2px] border border-[#D4D3CC] bg-[#FAFAF8] px-2.5 py-1">
                    <UserCircle size={14} weight="bold" className="text-[#0F766E]" />
                    <span className="font-mono-telemetry text-[11px] font-semibold text-[#141413]">
                      {authUser.username}
                    </span>
                    <span className="font-mono-telemetry rounded-[2px] border border-[#0F766E] bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-bold text-[#0F766E] uppercase">
                      {authUser.role}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={handleLogout}
                    className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#D4D3CC] bg-white px-2.5 py-1 text-xs font-semibold text-[#141413] transition hover:border-[#B91C1C] hover:text-[#B91C1C] active:translate-y-[1px]"
                  >
                    <SignOut size={14} weight="bold" />
                    <span>Đăng xuất</span>
                  </button>
                </div>
              ) : null}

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
                {health?.auth_enabled && authUser ? (
                  <div className="mt-2 flex items-center justify-between border-t border-[#D4D3CC] pt-2.5">
                    <span className="font-mono-telemetry text-xs font-semibold text-[#141413]">
                      {authUser.username} ({authUser.role.toUpperCase()})
                    </span>
                    <button
                      type="button"
                      onClick={handleLogout}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-[2px] border border-[#B91C1C] bg-white px-2.5 py-1 text-xs font-semibold text-[#B91C1C]"
                    >
                      <SignOut size={13} weight="bold" />
                      Đăng xuất
                    </button>
                  </div>
                ) : null}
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
                userRole={authUser?.role}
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
                userRole={authUser?.role}
              />
            ) : null}
          </motion.div>
        </main>

        {/* Compact Architectural Footer */}
        <footer className="border-t border-[#D4D3CC] bg-white">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-[11px] text-[#52555A] sm:px-6">
            <span className="font-mono-telemetry">
              VN Toll Vehicle Counting · Operations & 4-Model Benchmark UI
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
