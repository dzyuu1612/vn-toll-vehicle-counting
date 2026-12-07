import type {
  AnalyticsSummaryResponse,
  CameraCreatePayload,
  CameraRead,
  CountingLineRead,
  CountingLineUpsertPayload,
  HealthCheckResponse,
  JobStartPayload,
  LiveWsMessage,
  ModelRunRead,
  PaginatedEventsResponse,
  StationRead,
  Step5BenchmarkResponse,
  Step6BenchmarkResponse,
  SystemHealthLogRead,
  Timeseries5mRow,
  UploadVideoResponse,
  WsConnectionStatus,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as {
        detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
      };
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      } else if (body && Array.isArray(body.detail)) {
        const msgs = body.detail
          .map((item) => {
            if (typeof item === "string") return item;
            const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
            const msg = item.msg ?? "";
            return loc && msg ? `${loc}: ${msg}` : msg;
          })
          .filter(Boolean);
        if (msgs.length > 0) {
          detail = msgs.join("; ");
        }
      }
    } catch {
      // keep fallback detail
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

function buildQuery(params: Record<string, string | number | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== undefined && val !== null && val !== "") {
      sp.set(key, String(val));
    }
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : "";
}

export function fetchHealth(): Promise<HealthCheckResponse> {
  return requestJson<HealthCheckResponse>("/api/v1/health");
}

export function fetchStations(): Promise<StationRead[]> {
  return requestJson<StationRead[]>("/api/v1/stations");
}

export function fetchCameras(stationId?: string): Promise<CameraRead[]> {
  return requestJson<CameraRead[]>(`/api/v1/cameras${buildQuery({ station_id: stationId })}`);
}

export function createCamera(payload: CameraCreatePayload): Promise<CameraRead> {
  return requestJson<CameraRead>("/api/v1/cameras", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchCameraLines(cameraId: string): Promise<CountingLineRead[]> {
  return requestJson<CountingLineRead[]>(
    `/api/v1/cameras/${encodeURIComponent(cameraId)}/lines`,
  );
}

export function saveCameraLine(
  cameraId: string,
  payload: CountingLineUpsertPayload,
): Promise<CountingLineRead> {
  return requestJson<CountingLineRead>(
    `/api/v1/cameras/${encodeURIComponent(cameraId)}/lines`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

export function getCameraSnapshotUrl(cameraId: string, bustTs?: number): string {
  const qs = bustTs !== undefined ? `?t=${bustTs}` : "";
  return `/api/v1/cameras/${encodeURIComponent(cameraId)}/snapshot${qs}`;
}

export async function uploadVideo(file: File): Promise<UploadVideoResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<UploadVideoResponse>("/api/v1/jobs/upload-video", {
    method: "POST",
    body: formData,
  });
}

export function startJob(payload: JobStartPayload): Promise<ModelRunRead> {
  return requestJson<ModelRunRead>("/api/v1/jobs/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchJobs(cameraId?: string, limit = 50): Promise<ModelRunRead[]> {
  return requestJson<ModelRunRead[]>(
    `/api/v1/jobs${buildQuery({ camera_id: cameraId, limit })}`,
  );
}

export function fetchJob(runId: string): Promise<ModelRunRead> {
  return requestJson<ModelRunRead>(`/api/v1/jobs/${encodeURIComponent(runId)}`);
}

export function stopJob(runId: string): Promise<ModelRunRead> {
  return requestJson<ModelRunRead>(`/api/v1/jobs/${encodeURIComponent(runId)}/stop`, {
    method: "POST",
  });
}

export interface AnalyticsFilterParams {
  camera_id?: string | null;
  run_id?: string | null;
  direction?: string | null;
  vehicle_class?: string | null;
  start_utc?: string | null;
  end_utc?: string | null;
  limit?: number;
  offset?: number;
}

export function fetchAnalyticsSummary(
  params: AnalyticsFilterParams = {},
): Promise<AnalyticsSummaryResponse> {
  return requestJson<AnalyticsSummaryResponse>(
    `/api/v1/analytics/summary${buildQuery({
      camera_id: params.camera_id,
      run_id: params.run_id,
      start_utc: params.start_utc,
      end_utc: params.end_utc,
    })}`,
  );
}

export function fetchTimeseries5m(
  params: AnalyticsFilterParams = {},
): Promise<Timeseries5mRow[]> {
  return requestJson<Timeseries5mRow[]>(
    `/api/v1/analytics/timeseries-5m${buildQuery({
      camera_id: params.camera_id,
      run_id: params.run_id,
      direction: params.direction,
      vehicle_class: params.vehicle_class,
      start_utc: params.start_utc,
      end_utc: params.end_utc,
    })}`,
  );
}

export function fetchEvents(
  params: AnalyticsFilterParams = {},
): Promise<PaginatedEventsResponse> {
  return requestJson<PaginatedEventsResponse>(
    `/api/v1/analytics/events${buildQuery({
      camera_id: params.camera_id,
      run_id: params.run_id,
      direction: params.direction,
      vehicle_class: params.vehicle_class,
      start_utc: params.start_utc,
      end_utc: params.end_utc,
      limit: params.limit,
      offset: params.offset,
    })}`,
  );
}

export function getExportUrl(
  format: "csv" | "xlsx",
  params: AnalyticsFilterParams = {},
): string {
  return `/api/v1/analytics/export${buildQuery({
    format,
    camera_id: params.camera_id,
    run_id: params.run_id,
    start_utc: params.start_utc,
    end_utc: params.end_utc,
  })}`;
}

export function fetchBenchmarkStep5(): Promise<Step5BenchmarkResponse> {
  return requestJson<Step5BenchmarkResponse>("/api/v1/benchmarks/step5");
}

export function fetchBenchmarkStep6(): Promise<Step6BenchmarkResponse> {
  return requestJson<Step6BenchmarkResponse>("/api/v1/benchmarks/step6");
}

export function fetchHealthLogs(
  limit = 50,
  cameraId?: string,
  runId?: string,
): Promise<SystemHealthLogRead[]> {
  return requestJson<SystemHealthLogRead[]>(
    `/api/v1/health/logs${buildQuery({ limit, camera_id: cameraId, run_id: runId })}`,
  );
}

export function connectCameraLiveWs(
  cameraId: string,
  onMessage: (data: LiveWsMessage) => void,
  onStatus?: (status: WsConnectionStatus) => void,
  intervalMs = 500,
): () => void {
  let ws: WebSocket | null = null;
  let closedByCaller = false;
  let reconnectTimer: number | null = null;
  let attempt = 0;

  const connect = () => {
    if (closedByCaller) return;
    onStatus?.(attempt === 0 ? "connecting" : "reconnecting");
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/v1/cameras/${encodeURIComponent(cameraId)}/live?interval_ms=${intervalMs}`;
    ws = new WebSocket(url);

    ws.onopen = () => {
      attempt = 0;
      onStatus?.("connected");
    };

    ws.onmessage = (event: MessageEvent<string>) => {
      try {
        const parsed = JSON.parse(event.data) as LiveWsMessage;
        onMessage(parsed);
      } catch {
        // ignore malformed telemetry packet
      }
    };

    ws.onerror = () => {
      ws?.close();
    };

    ws.onclose = () => {
      if (closedByCaller) {
        onStatus?.("closed");
        return;
      }
      attempt += 1;
      onStatus?.("reconnecting");
      const delayMs = Math.min(1000 * Math.pow(1.5, Math.min(attempt, 5)), 8000);
      reconnectTimer = window.setTimeout(connect, delayMs);
    };
  };

  connect();

  return () => {
    closedByCaller = true;
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
    }
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    onStatus?.("closed");
  };
}
