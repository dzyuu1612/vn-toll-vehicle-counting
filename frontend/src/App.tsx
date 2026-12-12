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
  { id: "live", label: "Giám sát", icon: VideoCamera },
  { id: "analytics", label: "Thống kê", icon: ChartBar },
  { id: "benchmarks", label: "So sánh AI", icon: Scales },
  { id: "system", label: "Hệ thống", icon: HardDrives },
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
        <div className="bg-editorial-canvas flex min-h-[100dvh] flex-col items-center justify-center px-4 py-10 text-[#18181B]">
          <div className="w-full max-w-sm rounded-2xl border border-[#EAE9E4] bg-white shadow-[0_2px_12px_rgba(15,23,42,0.04)]">
            <div className="border-b border-[#F1F0EC] px-6 py-5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-telemetry text-[11px] font-medium text-[#6B6A65]">
                  VN_TOLL_STATION_01
                </span>
                <span className="font-mono-telemetry inline-flex items-center gap-1 rounded-full border border-[#CBE8DA] bg-[#EDF7F2] px-2.5 py-0.5 text-[10px] font-medium text-[#0F6B50]">
                  <LockKey size={11} weight="fill" />
                  RBAC
                </span>
              </div>
              <h1 className="mt-3 text-lg font-semibold tracking-tight text-[#18181B]">
                Đăng nhập hệ thống đếm xe
              </h1>
              <p className="mt-1 text-xs leading-relaxed text-[#6B6A65]">
                Xác thực tài khoản để theo dõi luồng camera, chỉnh vạch đếm và xem báo cáo lưu lượng.
              </p>
            </div>

            <form onSubmit={handleLoginSubmit} className="space-y-4 p-6">
              {loginError ? (
                <div
                  role="alert"
                  className="rounded-lg border border-[#F5C2C0] bg-[#FDECEC] px-3.5 py-2.5 text-xs font-medium text-[#B42318]"
                >
                  {loginError}
                </div>
              ) : null}

              <div>
                <label
                  htmlFor="login-username"
                  className="mb-1.5 block text-xs font-medium text-[#3F3F46]"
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
                  className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="login-password"
                  className="mb-1.5 block text-xs font-medium text-[#3F3F46]"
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
                  className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-[#FBFBF9] px-3 py-2 text-xs text-[#18181B] transition focus:border-[#18181B] focus:bg-white focus:outline-none"
                />
              </div>

              <button
                type="submit"
                disabled={loggingIn}
                className="w-full cursor-pointer rounded-lg bg-[#18181B] px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-[#323236] disabled:cursor-not-allowed disabled:opacity-60 active:scale-[0.98]"
              >
                {loggingIn ? "Đang xác thực..." : "Đăng nhập"}
              </button>

              <p className="font-mono-telemetry pt-1 text-center text-[11px] text-[#8B8A84]">
                Phân quyền: admin · operator · auditor
              </p>
            </form>
          </div>
        </div>
      </MotionConfig>
    );
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="bg-editorial-canvas flex min-h-[100dvh] flex-col text-[#18181B]">
        {/* Clean Minimalist Sticky Navigation */}
        <header className="sticky top-0 z-30 border-b border-[#EAE9E4] bg-white/90 backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-[1380px] items-center justify-between gap-4 px-4 sm:px-6">
            {/* Brand */}
            <div className="flex min-w-0 items-center gap-2.5">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#18181B] text-[11px] font-semibold tracking-tight text-white">
                VN
              </div>
              <div className="min-w-0">
                <span className="block truncate text-sm font-semibold tracking-tight text-[#18181B]">
                  Toll Vision
                </span>
              </div>
              <span className="font-mono-telemetry hidden rounded-full border border-[#EAE9E4] bg-[#F7F6F2] px-2 py-0.5 text-[10px] font-medium text-[#6B6A65] sm:inline-flex">
                {health?.cuda_available ? "GPU Ready" : "CPU Mode"}
              </span>
            </div>

            {/* Desktop Navigation Tabs */}
            <nav
              aria-label="Điều hướng chính"
              className="hidden items-center gap-1 rounded-xl border border-[#EAE9E4] bg-[#F7F6F2] p-1 md:flex"
            >
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => handleTabSelect(tab.id)}
                    className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition active:scale-[0.98] ${
                      isActive
                        ? "bg-white text-[#18181B] shadow-[0_1px_2px_rgba(15,23,42,0.06)]"
                        : "text-[#6B6A65] hover:text-[#18181B]"
                    }`}
                  >
                    <Icon size={14} weight={isActive ? "fill" : "regular"} />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>

            {/* Right Status + User Badge + Mobile Toggle */}
            <div className="flex items-center gap-2">
              {health?.auth_enabled && authUser ? (
                <div className="hidden items-center gap-2 sm:flex">
                  <div className="inline-flex items-center gap-1.5 rounded-lg border border-[#EAE9E4] bg-[#FBFBF9] px-2.5 py-1">
                    <UserCircle size={14} weight="regular" className="text-[#0F6B50]" />
                    <span className="font-mono-telemetry text-[11px] font-medium text-[#18181B]">
                      {authUser.username}
                    </span>
                    <span className="font-mono-telemetry rounded-full bg-[#EDF7F2] px-1.5 py-0.5 text-[10px] font-medium text-[#0F6B50] uppercase">
                      {authUser.role}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={handleLogout}
                    className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-1 text-xs font-medium text-[#52525B] transition hover:border-[#F5C2C0] hover:text-[#B42318] active:scale-[0.98]"
                  >
                    <SignOut size={13} weight="regular" />
                    <span>Thoát</span>
                  </button>
                </div>
              ) : null}

              <div className="hidden items-center gap-1.5 rounded-full border border-[#EAE9E4] bg-white px-2.5 py-1 lg:flex">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health?.status === "ok" ? "bg-[#10B981]" : "bg-[#EF4444]"
                  }`}
                />
                <span className="font-mono-telemetry text-[11px] font-medium text-[#52525B]">
                  {health?.status === "ok" ? "Online" : "Offline"}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setMobileMenuOpen((v) => !v)}
                aria-label="Mở menu điều hướng"
                className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-[#EAE9E4] bg-white p-1.5 text-[#18181B] md:hidden"
              >
                {mobileMenuOpen ? <X size={18} weight="regular" /> : <List size={18} weight="regular" />}
              </button>
            </div>
          </div>

          {/* Mobile Drawer */}
          {mobileMenuOpen ? (
            <div className="border-t border-[#EAE9E4] bg-white px-4 py-3 md:hidden">
              <div className="flex flex-col gap-1">
                {TABS.map((tab) => {
                  const Icon = tab.icon;
                  const isActive = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => handleTabSelect(tab.id)}
                      className={`inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-lg px-3 py-2 text-xs font-medium ${
                        isActive
                          ? "bg-[#18181B] text-white"
                          : "bg-transparent text-[#52525B] hover:bg-[#F7F6F2]"
                      }`}
                    >
                      <Icon size={15} weight={isActive ? "fill" : "regular"} />
                      <span>{tab.label}</span>
                    </button>
                  );
                })}
                {health?.auth_enabled && authUser ? (
                  <div className="mt-2 flex items-center justify-between border-t border-[#EAE9E4] pt-2.5">
                    <span className="font-mono-telemetry text-xs font-medium text-[#18181B]">
                      {authUser.username} ({authUser.role.toUpperCase()})
                    </span>
                    <button
                      type="button"
                      onClick={handleLogout}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[#F5C2C0] bg-white px-2.5 py-1 text-xs font-medium text-[#B42318]"
                    >
                      <SignOut size={13} weight="regular" />
                      Thoát
                    </button>
                  </div>
                ) : null}
              </div>
            </div>
          ) : null}
        </header>

        {/* Main Workspace */}
        <main className="mx-auto w-full max-w-[1380px] flex-1 px-4 py-6 sm:px-6">
          {bootError ? (
            <div className="mb-4">
              <InlineErrorBanner message={bootError} onRetry={loadSystemState} />
            </div>
          ) : null}

          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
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
      </div>
    </MotionConfig>
  );
}

export default App;
