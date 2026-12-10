import { Platform } from "react-native";
import type {
  AestheticMemoryItem,
  HarnessSSEEvent,
  SessionDetail,
  StyleCard,
} from "./types";

let apiBaseUrl = "http://127.0.0.1:8000";

export function getApiBaseUrl(): string {
  return apiBaseUrl;
}

export function setApiBaseUrl(url: string): void {
  apiBaseUrl = url.replace(/\/+$/, "");
}

export function resolveMediaUrl(relPath: string | null | undefined): string | null {
  if (!relPath) return null;
  if (relPath.startsWith("http://") || relPath.startsWith("https://")) {
    return relPath;
  }
  return `${apiBaseUrl}${relPath.startsWith("/") ? "" : "/"}${relPath}`;
}

export interface PickedPhotoAsset {
  uri: string;
  fileName?: string | null;
  mimeType?: string | null;
  file?: File;
}

async function appendPhotoToFormData(
  form: FormData,
  fieldName: string,
  asset: PickedPhotoAsset
): Promise<void> {
  const filename = asset.fileName || "photo.jpg";
  const mimeType = asset.mimeType || "image/jpeg";

  if (Platform.OS === "web") {
    if (asset.file) {
      form.append(fieldName, asset.file, filename);
    } else {
      const resp = await fetch(asset.uri);
      const blob = await resp.blob();
      form.append(fieldName, blob, filename);
    }
  } else {
    form.append(fieldName, {
      uri: asset.uri,
      name: filename,
      type: mimeType,
    } as any);
  }
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const resp = await fetch(`${apiBaseUrl}/health`);
    return resp.ok;
  } catch {
    return false;
  }
}

export async function createSessionWithPhoto(
  asset: PickedPhotoAsset,
  userId = "default_user"
): Promise<{ session_id: string; original_image_url: string }> {
  const form = new FormData();
  form.append("user_id", userId);
  await appendPhotoToFormData(form, "file", asset);

  const resp = await fetch(`${apiBaseUrl}/api/v1/sessions`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`上传原图失败: ${text}`);
  }
  return resp.json();
}

/**
 * 跨端原生兼容 SSE 流式解析器（同时兼容 iOS Hermes XMLHttpRequest 与桌面浏览器，无需额外原生模块）
 */
function streamSSE(
  method: "GET" | "POST",
  url: string,
  body: Record<string, any> | null,
  onEvent: (ev: HarnessSSEEvent) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(method, url, true);
    xhr.setRequestHeader("Accept", "text/event-stream");
    if (body) {
      xhr.setRequestHeader("Content-Type", "application/json");
    }

    let processedIndex = 0;

    const consumeChunks = () => {
      const text = xhr.responseText || "";
      const unprocessed = text.slice(processedIndex);
      const blocks = unprocessed.split("\n\n");
      // 最后一块可能尚未接收完整，留待下次 onprogress
      const completeCount = xhr.readyState === XMLHttpRequest.DONE ? blocks.length : blocks.length - 1;

      for (let i = 0; i < completeCount; i++) {
        const block = blocks[i];
        processedIndex += block.length + 2;
        const trimmed = block.trim();
        if (!trimmed) continue;

        let dataLine = "";
        for (const line of trimmed.split("\n")) {
          if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (dataLine) {
          try {
            const parsed = JSON.parse(dataLine) as HarnessSSEEvent;
            onEvent(parsed);
          } catch {
            // ignore partial malformed json
          }
        }
      }
    };

    xhr.onprogress = consumeChunks;
    xhr.onload = () => {
      consumeChunks();
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve();
      } else {
        reject(new Error(`流式请求异常 (${xhr.status}): ${xhr.responseText}`));
      }
    };
    xhr.onerror = () => reject(new Error("网络连接失败，请确认后端服务已启动"));
    xhr.send(body ? JSON.stringify(body) : null);
  });
}

export function streamAutoGrade(
  sessionId: string,
  onEvent: (ev: HarnessSSEEvent) => void
): Promise<void> {
  return streamSSE("GET", `${apiBaseUrl}/api/v1/sessions/${sessionId}/auto-grade/stream`, null, onEvent);
}

export function streamChatRefine(
  sessionId: string,
  instruction: string,
  onEvent: (ev: HarnessSSEEvent) => void,
  switchStyleId?: string
): Promise<void> {
  return streamSSE(
    "POST",
    `${apiBaseUrl}/api/v1/sessions/${sessionId}/refine/stream`,
    { instruction, switch_style_id: switchStyleId || null },
    onEvent
  );
}

export async function fetchSessionDetail(sessionId: string): Promise<SessionDetail> {
  const resp = await fetch(`${apiBaseUrl}/api/v1/sessions/${sessionId}`);
  if (!resp.ok) throw new Error("获取会话详情失败");
  return resp.json();
}

export async function rollbackCheckpoint(
  sessionId: string,
  targetCheckpointId: string
): Promise<void> {
  const resp = await fetch(`${apiBaseUrl}/api/v1/sessions/${sessionId}/rollback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_checkpoint_id: targetCheckpointId }),
  });
  if (!resp.ok) throw new Error("回退历史版本失败");
}

export async function fetchStyles(): Promise<StyleCard[]> {
  const resp = await fetch(`${apiBaseUrl}/api/v1/styles`);
  if (!resp.ok) throw new Error("加载风格知识库失败");
  const data = await resp.json();
  return data.styles || [];
}

export async function ingestCustomStyleCard(
  name: string,
  notes: string,
  asset: PickedPhotoAsset
): Promise<StyleCard> {
  const form = new FormData();
  form.append("name", name);
  form.append("notes", notes);
  await appendPhotoToFormData(form, "file", asset);

  const resp = await fetch(`${apiBaseUrl}/api/v1/styles/ingest`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) throw new Error("样片入库失败");
  const data = await resp.json();
  return data.style;
}

export async function fetchUserMemories(userId = "default_user"): Promise<AestheticMemoryItem[]> {
  const resp = await fetch(`${apiBaseUrl}/api/v1/memories?user_id=${encodeURIComponent(userId)}`);
  if (!resp.ok) return [];
  const data = await resp.json();
  return data.memories || [];
}
