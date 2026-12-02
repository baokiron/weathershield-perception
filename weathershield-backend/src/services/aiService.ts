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
}

export class AiServiceError extends Error {
  public readonly statusCode: 502 | 504;

  constructor(statusCode: 502 | 504, message: string) {
    super(message);
    this.name = 'AiServiceError';
    this.statusCode = statusCode;
  }
}

const DEFAULT_TIMEOUT_MS = 15000;

export const isAiServiceConfigured = (): boolean => {
  return Boolean(process.env.AI_SERVICE_URL?.trim());
};

const resolveDetectEndpoint = (rawUrl: string): string => {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  return trimmed.endsWith('/detect') ? trimmed : `${trimmed}/detect`;
};

const getTimeoutMs = (): number => {
  const parsed = Number(process.env.AI_SERVICE_TIMEOUT_MS);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_TIMEOUT_MS;
};

interface RawDetectionItem {
  id?: unknown;
  label?: unknown;
  class?: unknown;
  name?: unknown;
  confidence?: unknown;
  score?: unknown;
  box?: { x?: unknown; y?: unknown; width?: unknown; height?: unknown };
  bbox?: unknown;
}

const normalizeDetection = (raw: RawDetectionItem, index: number): DetectionItem | null => {
  const rawLabel = raw.label ?? raw.class ?? raw.name;
  const label = typeof rawLabel === 'string' && rawLabel.trim() ? rawLabel.trim() : 'unknown';

  const rawConfidence = raw.confidence ?? raw.score;
  const confidence = typeof rawConfidence === 'number' && Number.isFinite(rawConfidence)
    ? rawConfidence
    : 0;

  let box: DetectionBox | null = null;

  if (
    raw.box &&
    typeof raw.box.x === 'number' &&
    typeof raw.box.y === 'number' &&
    typeof raw.box.width === 'number' &&
    typeof raw.box.height === 'number'
  ) {
    box = {
      x: raw.box.x,
      y: raw.box.y,
      width: raw.box.width,
      height: raw.box.height,
    };
  } else if (
    Array.isArray(raw.bbox) &&
    raw.bbox.length === 4 &&
    raw.bbox.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    const [x1, y1, x2, y2] = raw.bbox as [number, number, number, number];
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

  const endpoint = resolveDetectEndpoint(rawUrl);
  const timeout = getTimeoutMs();
  const startedAt = Date.now();

  try {
    const response = await axios.post(
      endpoint,
      {
        imageUrl,
        image_url: imageUrl,
        weatherMode,
      },
      { timeout }
    );

    const payload = response.data;
    if (!payload || !Array.isArray(payload.detections)) {
      throw new AiServiceError(502, 'Invalid response format from AI service');
    }

    const detections = (payload.detections as RawDetectionItem[])
      .map(normalizeDetection)
      .filter((item): item is DetectionItem => item !== null);

    const elapsedMs = Date.now() - startedAt;
    const rawTime = payload.processingTimeMs ?? payload.processing_time_ms;
    const processingTimeMs =
      typeof rawTime === 'number' && Number.isFinite(rawTime) && rawTime >= 0
        ? Math.round(rawTime)
        : elapsedMs;

    return {
      status: 'success',
      processingTimeMs,
      detections,
    };
  } catch (err) {
    if (err instanceof AiServiceError) {
      throw err;
    }

    if (axios.isAxiosError(err)) {
      if (err.code === 'ECONNABORTED' || err.code === 'ETIMEDOUT') {
        throw new AiServiceError(504, 'AI service request timed out');
      }

      const upstreamStatus = err.response?.status;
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
