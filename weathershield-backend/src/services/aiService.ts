import axios from 'axios';

export interface DetectionBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectionItem {
  id: string;
  label: string;
  confidence: number;
  box: DetectionBox;
}

export interface DetectionResult {
  status: 'success';
  processingTimeMs: number;
  detections: DetectionItem[];
  weatherType?: string;
}

export type AiServiceStatusCode = 429 | 502 | 503 | 504;

export class AiServiceError extends Error {
  public readonly statusCode: AiServiceStatusCode;

  constructor(statusCode: AiServiceStatusCode, message: string) {
    super(message);
    this.name = 'AiServiceError';
    this.statusCode = statusCode;
  }
}

// Render Free cold start (~55s) + ONNX CPU inference (~6.5-15s)
const DEFAULT_TIMEOUT_MS = 65000;
const IMAGE_DOWNLOAD_TIMEOUT_MS = 15000;
const ALLOWED_WEATHER_MODES = new Set(['auto', 'clear', 'rain', 'fog', 'night']);

export const isAiServiceConfigured = (): boolean => {
  return Boolean(process.env.AI_SERVICE_URL?.trim());
};

const resolvePredictEndpoint = (rawUrl: string): string => {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  return trimmed.endsWith('/predict') ? trimmed : `${trimmed}/predict`;
};

const getTimeoutMs = (): number => {
  const parsed = Number(process.env.AI_SERVICE_TIMEOUT_MS);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_TIMEOUT_MS;
};

const sanitizeWeatherMode = (weatherMode: string): string => {
  const normalized = weatherMode.trim().toLowerCase();
  return ALLOWED_WEATHER_MODES.has(normalized) ? normalized : 'auto';
};

const extensionFromContentType = (contentType: string): string => {
  if (contentType.includes('png')) return 'png';
  if (contentType.includes('webp')) return 'webp';
  return 'jpg';
};

const downloadImageFromUrl = async (
  imageUrl: string
): Promise<{ data: ArrayBuffer; contentType: string; filename: string }> => {
  try {
    const response = await axios.get<ArrayBuffer>(imageUrl, {
      responseType: 'arraybuffer',
      timeout: IMAGE_DOWNLOAD_TIMEOUT_MS,
    });

    const rawContentType = response.headers['content-type'];
    const contentType =
      typeof rawContentType === 'string' && rawContentType.startsWith('image/')
        ? rawContentType.split(';')[0].trim()
        : 'image/jpeg';

    const ext = extensionFromContentType(contentType);
    const rawBytes = new Uint8Array(response.data);
    const copy = new Uint8Array(rawBytes.byteLength);
    copy.set(rawBytes);

    return {
      data: copy.buffer,
      contentType,
      filename: `upload.${ext}`,
    };
  } catch (err) {
    if (axios.isAxiosError(err) && (err.code === 'ECONNABORTED' || err.code === 'ETIMEDOUT')) {
      throw new AiServiceError(504, 'Timed out while fetching uploaded image');
    }
    throw new AiServiceError(502, 'Failed to fetch uploaded image for AI detection');
  }
};

interface RawDetectionItem {
  id?: unknown;
  label?: unknown;
  class?: unknown;
  name?: unknown;
  confidence?: unknown;
  score?: unknown;
  box?: unknown;
  bbox?: unknown;
}

const isNumberQuad = (value: unknown): value is [number, number, number, number] =>
  Array.isArray(value) &&
  value.length === 4 &&
  value.every((v) => typeof v === 'number' && Number.isFinite(v));

const isBoxObject = (
  value: unknown
): value is { x: number; y: number; width: number; height: number } => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.x === 'number' &&
    typeof candidate.y === 'number' &&
    typeof candidate.width === 'number' &&
    typeof candidate.height === 'number'
  );
};

const normalizeDetection = (raw: RawDetectionItem, index: number): DetectionItem | null => {
  const rawLabel = raw.label ?? raw.class ?? raw.name;
  const label = typeof rawLabel === 'string' && rawLabel.trim() ? rawLabel.trim() : 'unknown';

  const rawConfidence = raw.confidence ?? raw.score;
  const confidence =
    typeof rawConfidence === 'number' && Number.isFinite(rawConfidence) ? rawConfidence : 0;

  let box: DetectionBox | null = null;

  if (isNumberQuad(raw.box)) {
    // weathershield-ai returns [x1, y1, x2, y2] in original image pixels
    const [x1, y1, x2, y2] = raw.box;
    box = {
      x: x1,
      y: y1,
      width: Math.max(0, x2 - x1),
      height: Math.max(0, y2 - y1),
    };
  } else if (isBoxObject(raw.box)) {
    box = {
      x: raw.box.x,
      y: raw.box.y,
      width: raw.box.width,
      height: raw.box.height,
    };
  } else if (isNumberQuad(raw.bbox)) {
    const [x1, y1, x2, y2] = raw.bbox;
    box = {
      x: x1,
      y: y1,
      width: Math.max(0, x2 - x1),
      height: Math.max(0, y2 - y1),
    };
  }

  if (!box) {
    return null;
  }

  const id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : `det-${index + 1}`;
  return { id, label, confidence, box };
};

export const requestAiDetection = async (
  imageUrl: string,
  weatherMode = 'auto'
): Promise<DetectionResult> => {
  const rawUrl = process.env.AI_SERVICE_URL;
  if (!rawUrl?.trim()) {
    throw new AiServiceError(502, 'AI_SERVICE_URL is not configured');
  }

  const endpoint = resolvePredictEndpoint(rawUrl);
  const timeout = getTimeoutMs();
  const safeWeatherMode = sanitizeWeatherMode(weatherMode);

  const { data, contentType, filename } = await downloadImageFromUrl(imageUrl);

  const formData = new FormData();
  formData.append('file', new Blob([data], { type: contentType }), filename);
  formData.append('weather_mode', safeWeatherMode);

  const startedAt = Date.now();

  try {
    const response = await axios.post(endpoint, formData, { timeout });
    const payload = response.data;

    if (!payload || !Array.isArray(payload.detections)) {
      throw new AiServiceError(502, 'Invalid response format from AI service');
    }

    const detections = (payload.detections as RawDetectionItem[])
      .map(normalizeDetection)
      .filter((item): item is DetectionItem => item !== null);

    const elapsedMs = Date.now() - startedAt;
    const rawTime =
      payload.timing_ms?.total ?? payload.processingTimeMs ?? payload.processing_time_ms;
    const processingTimeMs =
      typeof rawTime === 'number' && Number.isFinite(rawTime) && rawTime >= 0
        ? Math.round(rawTime)
        : elapsedMs;

    const weatherType =
      typeof payload.weather_type === 'string' ? payload.weather_type : undefined;

    return {
      status: 'success',
      processingTimeMs,
      detections,
      ...(weatherType ? { weatherType } : {}),
    };
  } catch (err) {
    if (err instanceof AiServiceError) {
      throw err;
    }

    if (axios.isAxiosError(err)) {
      if (err.code === 'ECONNABORTED' || err.code === 'ETIMEDOUT') {
        throw new AiServiceError(
          504,
          'AI service request timed out (server may be waking up, please try again)'
        );
      }

      const upstreamStatus = err.response?.status;
      if (upstreamStatus === 429) {
        throw new AiServiceError(429, 'AI service is busy, please try again in a few seconds');
      }
      if (upstreamStatus === 503) {
        throw new AiServiceError(503, 'AI model is still loading, please try again shortly');
      }

      throw new AiServiceError(
        502,
        upstreamStatus
          ? `AI service responded with status ${upstreamStatus}`
          : 'Unable to reach AI service'
      );
    }

    throw new AiServiceError(502, 'Unexpected error while calling AI service');
  }
};
