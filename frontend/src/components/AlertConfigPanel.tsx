import { useEffect, useState } from "react";
import {
  Bell,
  BellSlash,
  CaretDown,
  CaretRight,
  CheckCircle,
  FloppyDisk,
  LockSimple,
  PaperPlaneTilt,
  Trash,
  WarningCircle,
} from "@phosphor-icons/react";
import {
  fetchAlertConfig,
  pruneEvidenceSnapshots,
  saveAlertConfig,
  sendTestAlert,
} from "../api/client";
import type {
  AlertRuleRead,
  AlertTestResponse,
  PruneSnapshotsResponse,
} from "../types/api";

const VN6_ALERT_CHIPS: ReadonlyArray<{ key: string; label: string }> = [
  { key: "container_trailer", label: "Container" },
  { key: "truck", label: "Xe tải" },
  { key: "bus", label: "Xe buýt" },
  { key: "car", label: "Ô tô" },
  { key: "motorbike", label: "Xe máy" },
  { key: "bicycle", label: "Xe đạp" },
];

type DirectionFilterMode = "both" | "inbound" | "outbound";

function inferDirectionMode(directions: string[]): DirectionFilterMode {
  if (!directions || directions.length === 0) return "both";
  const hasIn = directions.some((d) => d.toLowerCase().includes("inbound"));
  const hasOut = directions.some((d) => d.toLowerCase().includes("outbound"));
  if (hasIn && !hasOut) return "inbound";
  if (hasOut && !hasIn) return "outbound";
  return "both";
}

function directionModeToList(mode: DirectionFilterMode): string[] {
  if (mode === "inbound") return ["inbound"];
  if (mode === "outbound") return ["outbound"];
  return [];
}

interface AlertConfigPanelProps {
  cameraId: string;
  readOnly?: boolean;
  onRuleChange?: (rule: AlertRuleRead) => void;
}

export function AlertConfigPanel({
  cameraId,
  readOnly = false,
  onRuleChange,
}: AlertConfigPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [pruning, setPruning] = useState(false);

  const [rule, setRule] = useState<AlertRuleRead | null>(null);
  const [enabled, setEnabled] = useState(true);
  const [popupEnabled, setPopupEnabled] = useState(true);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [filterClasses, setFilterClasses] = useState<string[]>([]);
  const [directionMode, setDirectionMode] = useState<DirectionFilterMode>("both");
  const [telegramEnabled, setTelegramEnabled] = useState(false);
  const [telegramTokenInput, setTelegramTokenInput] = useState("");
  const [telegramChatId, setTelegramChatId] = useState("");
  const [webhookEnabled, setWebhookEnabled] = useState(false);
  const [webhookUrl, setWebhookUrl] = useState("");
  const [retentionDays, setRetentionDays] = useState(7);
  const [cooldownS, setCooldownS] = useState(2);

  const [error, setError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<AlertTestResponse | null>(null);
  const [pruneResult, setPruneResult] = useState<PruneSnapshotsResponse | null>(null);

  const applyRuleToForm = (loaded: AlertRuleRead) => {
    setRule(loaded);
    setEnabled(loaded.enabled);
    setPopupEnabled(loaded.popup_enabled);
    setSoundEnabled(loaded.sound_enabled);
    setFilterClasses(loaded.filter_classes ?? []);
    setDirectionMode(inferDirectionMode(loaded.filter_directions ?? []));
    setTelegramEnabled(loaded.telegram_enabled);
    setTelegramTokenInput("");
    setTelegramChatId(loaded.telegram_chat_id ?? "");
    setWebhookEnabled(loaded.webhook_enabled);
    setWebhookUrl(loaded.webhook_url ?? "");
    setRetentionDays(Math.max(1, Math.min(90, loaded.snapshot_retention_days || 7)));
    setCooldownS(loaded.cooldown_s ?? 2);
    onRuleChange?.(loaded);
  };

  useEffect(() => {
    if (!cameraId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setSaveMessage(null);
    setTestResult(null);
    setPruneResult(null);

    fetchAlertConfig(cameraId)
      .then((loaded) => {
        if (cancelled) return;
        applyRuleToForm(loaded);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "Không thể tải cấu hình cảnh báo.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [cameraId]);

  const handleToggleClass = (clsKey: string) => {
    if (readOnly) return;
    setFilterClasses((prev) =>
      prev.includes(clsKey) ? prev.filter((c) => c !== clsKey) : [...prev, clsKey],
    );
  };

  const handleQuickSoundToggle = async (e: React.MouseEvent) => {
    e.stopPropagation();
    const nextSound = !soundEnabled;
    setSoundEnabled(nextSound);
    if (rule) {
      onRuleChange?.({ ...rule, sound_enabled: nextSound });
    }
    if (readOnly || !cameraId) return;
    try {
      const updated = await saveAlertConfig({ sound_enabled: nextSound }, cameraId);
      setRule(updated);
      onRuleChange?.(updated);
    } catch {
      // Revert silently if save failed
      setSoundEnabled(!nextSound);
    }
  };

  const handleSave = async () => {
    if (readOnly || !cameraId) return;
    setSaving(true);
    setError(null);
    setSaveMessage(null);
    try {
      const clampedRetention = Math.max(1, Math.min(90, Math.round(retentionDays || 7)));
      const clampedCooldown = Math.max(0, Math.min(3600, Number(cooldownS) || 0));
      const updated = await saveAlertConfig(
        {
          enabled,
          popup_enabled: popupEnabled,
          sound_enabled: soundEnabled,
          filter_classes: filterClasses,
          filter_directions: directionModeToList(directionMode),
          telegram_enabled: telegramEnabled,
          telegram_bot_token: telegramTokenInput.trim() || undefined,
          telegram_chat_id: telegramChatId.trim(),
          webhook_enabled: webhookEnabled,
          webhook_url: webhookUrl.trim(),
          snapshot_retention_days: clampedRetention,
          cooldown_s: clampedCooldown,
        },
        cameraId,
      );
      applyRuleToForm(updated);
      setSaveMessage("Đã lưu cấu hình cảnh báo & giám sát 24/7.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không thể lưu cấu hình cảnh báo.");
    } finally {
      setSaving(false);
    }
  };

  const handleClearTelegramToken = async () => {
    if (readOnly || !cameraId) return;
    setSaving(true);
    setError(null);
    try {
      const updated = await saveAlertConfig({ clear_telegram_token: true }, cameraId);
      applyRuleToForm(updated);
      setSaveMessage("Đã xóa Telegram Bot Token.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không thể xóa Bot Token.");
    } finally {
      setSaving(false);
    }
  };

  const handleSendTest = async () => {
    if (readOnly || !cameraId) return;
    setTesting(true);
    setError(null);
    setTestResult(null);
    try {
      const res = await sendTestAlert(cameraId);
      setTestResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gửi thử thông báo thất bại.");
    } finally {
      setTesting(false);
    }
  };

  const handlePruneSnapshots = async () => {
    if (readOnly || !cameraId) return;
    setPruning(true);
    setError(null);
    setPruneResult(null);
    try {
      const clampedRetention = Math.max(1, Math.min(90, Math.round(retentionDays || 7)));
      const res = await pruneEvidenceSnapshots(clampedRetention, cameraId);
      setPruneResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không thể dọn ảnh bằng chứng cũ.");
    } finally {
      setPruning(false);
    }
  };

  const isActiveMonitoring =
    enabled && (popupEnabled || telegramEnabled || webhookEnabled);

  return (
    <div className="overflow-hidden rounded-2xl border border-[#EAE9E4] bg-white shadow-[0_1px_3px_rgba(15,23,42,0.03)]">
      {/* Collapsible Header */}
      <div
        role="button"
        tabIndex={0}
        onClick={() => setExpanded((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setExpanded((v) => !v);
          }
        }}
        className="flex w-full cursor-pointer items-center justify-between gap-2 px-4 py-3.5 text-left transition hover:bg-[#FBFBF9]"
      >
        <div className="flex min-w-0 items-center gap-2">
          {expanded ? (
            <CaretDown size={14} weight="bold" className="shrink-0 text-[#6B6A65]" />
          ) : (
            <CaretRight size={14} weight="bold" className="shrink-0 text-[#6B6A65]" />
          )}
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              isActiveMonitoring ? "bg-[#10B981]" : "bg-[#A1A1AA]"
            }`}
            title={isActiveMonitoring ? "Cảnh báo đang bật" : "Cảnh báo đang tắt"}
          />
          <span className="truncate text-xs font-semibold text-[#18181B]">
            Cảnh báo & Giám sát 24/7
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handleQuickSoundToggle}
            title={soundEnabled ? "Tắt âm báo nhanh" : "Bật âm báo nhanh"}
            className={`inline-flex cursor-pointer items-center justify-center rounded-lg border p-1.5 transition active:scale-[0.96] ${
              soundEnabled
                ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                : "border-[#EAE9E4] bg-[#FBFBF9] text-[#8B8A84]"
            }`}
          >
            {soundEnabled ? (
              <Bell size={13} weight="fill" />
            ) : (
              <BellSlash size={13} weight="regular" />
            )}
          </button>
        </div>
      </div>

      {/* Expanded Body */}
      {expanded ? (
        <div className="space-y-4 border-t border-[#F1F0EC] p-4">
          {loading ? (
            <p className="text-xs text-[#8B8A84]">Đang tải cấu hình cảnh báo...</p>
          ) : (
            <>
              {readOnly ? (
                <div className="flex items-center gap-1.5 rounded-lg border border-[#F5DCAC] bg-[#FEF6E7] px-3 py-2 text-[11px] text-[#9A5B13]">
                  <LockSimple size={12} weight="fill" />
                  <span>Chế độ chỉ xem (Auditor): không thể thay đổi cấu hình cảnh báo.</span>
                </div>
              ) : null}

              {error ? (
                <div className="flex items-start gap-2 rounded-lg border border-[#F5C2C0] bg-[#FDECEC] px-3 py-2 text-xs text-[#B42318]">
                  <WarningCircle size={14} weight="fill" className="mt-0.5 shrink-0" />
                  <span>{error}</span>
                </div>
              ) : null}

              {saveMessage ? (
                <div className="flex items-center gap-2 rounded-lg border border-[#CBE8DA] bg-[#EDF7F2] px-3 py-2 text-xs font-medium text-[#0F6B50]">
                  <CheckCircle size={14} weight="fill" className="shrink-0" />
                  <span>{saveMessage}</span>
                </div>
              ) : null}

              {/* Browser Toast & Sound Toggles */}
              <div className="space-y-2 rounded-xl border border-[#F1F0EC] bg-[#FBFBF9] p-3">
                <label className="flex cursor-pointer items-center justify-between text-xs">
                  <span className="font-medium text-[#18181B]">Bật hệ thống cảnh báo</span>
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={enabled}
                    onChange={(e) => setEnabled(e.target.checked)}
                    className="h-4 w-4 accent-[#18181B]"
                  />
                </label>
                <label className="flex cursor-pointer items-center justify-between text-xs">
                  <span className="text-[#52525B]">Hiện Pop-up Toast trên màn hình</span>
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={popupEnabled}
                    onChange={(e) => setPopupEnabled(e.target.checked)}
                    className="h-4 w-4 accent-[#0F6B50]"
                  />
                </label>
                <label className="flex cursor-pointer items-center justify-between text-xs">
                  <span className="text-[#52525B]">Phát âm thanh (Web Audio Chime)</span>
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={soundEnabled}
                    onChange={(e) => setSoundEnabled(e.target.checked)}
                    className="h-4 w-4 accent-[#0F6B50]"
                  />
                </label>
              </div>

              {/* Class Filter Chips */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-[#52525B]">
                  Lọc loại phương tiện cảnh báo
                </span>
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    disabled={readOnly}
                    onClick={() => setFilterClasses([])}
                    className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                      filterClasses.length === 0
                        ? "border-[#18181B] bg-[#18181B] text-white"
                        : "border-[#EAE9E4] bg-[#FBFBF9] text-[#52525B] hover:bg-white"
                    }`}
                  >
                    Tất cả xe
                  </button>
                  {VN6_ALERT_CHIPS.map((chip) => {
                    const active = filterClasses.includes(chip.key);
                    return (
                      <button
                        key={chip.key}
                        type="button"
                        disabled={readOnly}
                        onClick={() => handleToggleClass(chip.key)}
                        className={`cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                          active
                            ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                            : "border-[#EAE9E4] bg-white text-[#52525B] hover:bg-[#FBFBF9]"
                        }`}
                      >
                        {chip.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Direction Filter */}
              <div>
                <span className="mb-1.5 block text-[11px] font-medium text-[#52525B]">
                  Chiều di chuyển
                </span>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: "both", label: "Cả 2 chiều" },
                      { id: "inbound", label: "Chỉ chiều VÀO" },
                      { id: "outbound", label: "Chỉ chiều RA" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      disabled={readOnly}
                      onClick={() => setDirectionMode(opt.id)}
                      className={`cursor-pointer rounded-lg border px-2 py-1.5 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
                        directionMode === opt.id
                          ? opt.id === "inbound"
                            ? "border-[#CBE8DA] bg-[#EDF7F2] text-[#0F6B50]"
                            : opt.id === "outbound"
                              ? "border-[#F5DCAC] bg-[#FEF6E7] text-[#9A5B13]"
                              : "border-[#18181B] bg-[#18181B] text-white"
                          : "border-[#EAE9E4] bg-white text-[#52525B] hover:bg-[#FBFBF9]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Telegram Bot */}
              <div className="space-y-2 rounded-xl border border-[#F1F0EC] bg-[#FBFBF9] p-3">
                <label className="flex cursor-pointer items-center justify-between text-xs font-medium text-[#18181B]">
                  <span>Telegram Bot (gửi kèm ảnh)</span>
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={telegramEnabled}
                    onChange={(e) => setTelegramEnabled(e.target.checked)}
                    className="h-4 w-4 accent-[#18181B]"
                  />
                </label>

                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <label
                      htmlFor="alert-tg-token"
                      className="text-[11px] text-[#52525B]"
                    >
                      Bot Token
                    </label>
                    {rule?.telegram_token_configured && !readOnly ? (
                      <button
                        type="button"
                        onClick={handleClearTelegramToken}
                        className="cursor-pointer text-[10px] font-medium text-[#B42318] hover:underline"
                      >
                        Xóa token
                      </button>
                    ) : null}
                  </div>
                  <input
                    id="alert-tg-token"
                    type="password"
                    disabled={readOnly}
                    value={telegramTokenInput}
                    onChange={(e) => setTelegramTokenInput(e.target.value)}
                    placeholder={
                      rule?.telegram_token_configured
                        ? `Đã lưu (${rule.telegram_token_masked ?? "****"}) · nhập để đổi`
                        : "123456789:ABCdefGHI..."
                    }
                    className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none disabled:opacity-60"
                  />
                </div>

                <div>
                  <label
                    htmlFor="alert-tg-chat"
                    className="mb-1 block text-[11px] text-[#52525B]"
                  >
                    Chat ID
                  </label>
                  <input
                    id="alert-tg-chat"
                    type="text"
                    disabled={readOnly}
                    value={telegramChatId}
                    onChange={(e) => setTelegramChatId(e.target.value)}
                    placeholder="-1001234567890"
                    className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none disabled:opacity-60"
                  />
                </div>
              </div>

              {/* Webhook */}
              <div className="space-y-2 rounded-xl border border-[#F1F0EC] bg-[#FBFBF9] p-3">
                <label className="flex cursor-pointer items-center justify-between text-xs font-medium text-[#18181B]">
                  <span>Webhook JSON (POST)</span>
                  <input
                    type="checkbox"
                    disabled={readOnly}
                    checked={webhookEnabled}
                    onChange={(e) => setWebhookEnabled(e.target.checked)}
                    className="h-4 w-4 accent-[#18181B]"
                  />
                </label>
                <input
                  id="alert-webhook-url"
                  type="url"
                  disabled={readOnly}
                  value={webhookUrl}
                  onChange={(e) => setWebhookUrl(e.target.value)}
                  placeholder="https://example.com/webhooks/traffic"
                  className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none disabled:opacity-60"
                />
              </div>

              {/* Retention & Cooldown */}
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label
                    htmlFor="alert-retention-days"
                    className="mb-1 block text-[11px] font-medium text-[#52525B]"
                  >
                    Lưu ảnh (1-90 ngày)
                  </label>
                  <input
                    id="alert-retention-days"
                    type="number"
                    min={1}
                    max={90}
                    disabled={readOnly}
                    value={retentionDays}
                    onChange={(e) => setRetentionDays(Number(e.target.value))}
                    className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none disabled:opacity-60"
                  />
                </div>
                <div>
                  <label
                    htmlFor="alert-cooldown-s"
                    className="mb-1 block text-[11px] font-medium text-[#52525B]"
                  >
                    Cooldown (giây)
                  </label>
                  <input
                    id="alert-cooldown-s"
                    type="number"
                    min={0}
                    max={3600}
                    step={0.5}
                    disabled={readOnly}
                    value={cooldownS}
                    onChange={(e) => setCooldownS(Number(e.target.value))}
                    className="font-mono-telemetry w-full rounded-lg border border-[#E5E4DE] bg-white px-2.5 py-1.5 text-xs text-[#18181B] focus:border-[#18181B] focus:outline-none disabled:opacity-60"
                  />
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={saving || readOnly}
                  onClick={handleSave}
                  className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-lg bg-[#18181B] px-3 py-2 text-xs font-semibold text-white transition hover:bg-[#323236] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
                >
                  <FloppyDisk size={13} weight="bold" />
                  {saving ? "Đang lưu..." : "Lưu cấu hình"}
                </button>

                <button
                  type="button"
                  disabled={testing || readOnly}
                  onClick={handleSendTest}
                  className="inline-flex cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[#EAE9E4] bg-white px-3 py-2 text-xs font-medium text-[#18181B] transition hover:bg-[#F7F6F2] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
                >
                  <PaperPlaneTilt size={13} weight="regular" />
                  {testing ? "Đang gửi..." : "Gửi thử thông báo"}
                </button>

                <button
                  type="button"
                  disabled={pruning || readOnly}
                  onClick={handlePruneSnapshots}
                  className="inline-flex cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[#EAE9E4] bg-white px-2.5 py-2 text-xs font-medium text-[#52525B] transition hover:bg-[#F7F6F2] hover:text-[#18181B] disabled:cursor-not-allowed disabled:opacity-45 active:scale-[0.98]"
                >
                  <Trash size={13} weight="regular" />
                  {pruning ? "Đang dọn..." : "Dọn ảnh cũ"}
                </button>
              </div>

              {/* Inline Test Result */}
              {testResult ? (
                <div className="space-y-1.5 rounded-xl border border-[#EAE9E4] bg-[#FBFBF9] p-3 text-[11px]">
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-semibold text-[#18181B]">Telegram:</span>
                    <span
                      className={`text-right ${
                        testResult.telegram.sent ? "text-[#0F6B50]" : "text-[#6B6A65]"
                      }`}
                    >
                      {testResult.telegram.sent ? "Đã gửi" : "Không gửi"} ·{" "}
                      {testResult.telegram.detail}
                    </span>
                  </div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-semibold text-[#18181B]">Webhook:</span>
                    <span
                      className={`text-right ${
                        testResult.webhook.sent ? "text-[#0F6B50]" : "text-[#6B6A65]"
                      }`}
                    >
                      {testResult.webhook.sent ? "Đã gửi" : "Không gửi"} ·{" "}
                      {testResult.webhook.detail}
                    </span>
                  </div>
                </div>
              ) : null}

              {/* Inline Prune Result */}
              {pruneResult ? (
                <div className="rounded-xl border border-[#CBE8DA] bg-[#EDF7F2] px-3 py-2 text-[11px] font-medium text-[#0F6B50]">
                  Đã dọn {pruneResult.deleted_files} ảnh cũ hơn{" "}
                  {pruneResult.retention_days} ngày (giải phóng{" "}
                  {(pruneResult.freed_bytes / 1024).toFixed(1)} KB).
                </div>
              ) : null}
            </>
          )}
        </div>
      ) : null}
    </div>
  );
}
