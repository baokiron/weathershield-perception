import { Request, Response } from 'express';
import AnalysisLog from '../models/AnalysisLog';
import {
  AiServiceError,
  DetectionResult,
  isAiServiceConfigured,
  requestAiDetection,
} from '../services/aiService';

const MOCK_INFERENCE_MS = 500;

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const runMockDetection = async (): Promise<DetectionResult> => {
  const startedAt = Date.now();
  await delay(MOCK_INFERENCE_MS);
  const processingTimeMs = Date.now() - startedAt;

  return {
    status: 'success',
    processingTimeMs,
    detections: [
      { id: 'det-1', label: 'car', confidence: 0.92, box: { x: 50, y: 80, width: 120, height: 100 } },
      { id: 'det-2', label: 'pedestrian', confidence: 0.85, box: { x: 60, y: 30, width: 50, height: 75 } },
    ],
  };
};

export const detectImage = async (req: Request, res: Response) => {
  const rawImageRef = req.body?.imageUrl ?? req.body?.filename;
  const imageUrl = typeof rawImageRef === 'string' ? rawImageRef.trim() : '';
  const weatherMode =
    typeof req.body?.weatherMode === 'string' && req.body.weatherMode.trim()
      ? req.body.weatherMode.trim()
      : 'auto';

  if (!imageUrl) {
    res.status(400).json({
      status: 'error',
      processingTimeMs: 0,
      detections: [],
      message: 'imageUrl or filename is required',
    });
    return;
  }

  let responseData: DetectionResult;

  try {
    responseData = isAiServiceConfigured()
      ? await requestAiDetection(imageUrl, weatherMode)
      : await runMockDetection();
  } catch (err) {
    if (err instanceof AiServiceError) {
      console.error(`AI service error (${err.statusCode}):`, err.message);
      res.status(err.statusCode).json({
        status: 'error',
        processingTimeMs: 0,
        detections: [],
        message: err.message,
      });
      return;
    }

    console.error('Detection error:', err);
    res.status(500).json({
      status: 'error',
      processingTimeMs: 0,
      detections: [],
      message: 'Internal detection error',
    });
    return;
  }

  try {
    await AnalysisLog.create({
      imageUrl,
      status: responseData.status,
      processingTimeMs: responseData.processingTimeMs,
      detections: responseData.detections.map(({ label, confidence, box }) => ({
        label,
        confidence,
        box,
      })),
    });
  } catch (err) {
    console.error('Failed to save analysis log:', err);
  }

  res.status(200).json(responseData);
};
