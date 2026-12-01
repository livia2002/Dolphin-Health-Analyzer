import type {
  AnalyzeResponse,
  ModelsStatusResponse,
  RegimeType,
} from "../types/api";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL as string | undefined
)?.replace(/\/+$/, "") || "http://localhost:8000";

async function extractErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as {
      detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
    };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      return body.detail
        .map((item) =>
          item.loc ? `${item.loc.join(".")}: ${item.msg ?? ""}` : item.msg ?? ""
        )
        .join("; ");
    }
  } catch {
    // Non-JSON error body
  }
  return `HTTP ${res.status} (${res.statusText || "Error de servidor"})`;
}

export async function fetchModelsStatus(
  signal?: AbortSignal
): Promise<ModelsStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/models/status`, {
    method: "GET",
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorDetail(res));
  }
  return (await res.json()) as ModelsStatusResponse;
}

export async function analyzeSpirometryFile(
  file: File,
  regime: RegimeType
): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("regime", regime);

  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    throw new Error(await extractErrorDetail(res));
  }
  return (await res.json()) as AnalyzeResponse;
}

export async function downloadExcelReport(
  sessionId: string,
  fallbackFilename: string
): Promise<void> {
  const res = await fetch(
    `${API_BASE_URL}/api/export/${encodeURIComponent(sessionId)}`,
    { method: "GET" }
  );
  if (!res.ok) {
    throw new Error(await extractErrorDetail(res));
  }

  const disposition = res.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="?([^";]+)"?/i);
  const downloadName = match?.[1] || fallbackFilename;

  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = downloadName;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
  }
}
