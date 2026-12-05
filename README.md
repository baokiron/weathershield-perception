# WeatherShield Perception

AI-powered perception dashboard that restores road images captured under adverse weather conditions — **rain, fog, and low-light night driving** — and detects traffic objects (`car`, `pedestrian`, `rider`, `traffic light`) for autonomous vehicle research.

## Live Deployment

| Service | Platform | URL |
|---|---|---|
| **Web Dashboard (Frontend)** | Vercel | https://weathershield-perception.vercel.app |
| **API Gateway (Backend)** | Render | https://weathershield-perception.onrender.com |
| **AI Engine (FastAPI + ONNX)** | Render | https://weathershield-perception-daf1.onrender.com (`/docs`, `/health`) |

> **Note (Render Free Tier):** Backend and AI services spin down after 15 minutes of inactivity. The first request after idle may take ~40–60 seconds while containers wake up and load the ONNX model.

---

## Overview & System Architecture

Standard object detection models perform well in clear daylight but suffer severe accuracy drops in bad weather. **WeatherShield Perception** solves this with a 3-tier, cloud-deployed architecture:

```text
┌─────────────────────────────┐
│  React + Vite Dashboard     │  (Vercel)
│  Upload + Split View Canvas │
└──────────────┬──────────────┘
               │ POST /upload, POST /api/v1/detect
               ▼
┌─────────────────────────────┐       ┌──────────────────────────┐
│  Express + TypeScript API   │──────▶│ Cloudinary (Image Store) │
│  Gateway (helmet, rateLimit)│──────▶│ MongoDB Atlas (Logs/KPI) │
└──────────────┬──────────────┘       └──────────────────────────┘
               │ POST /predict (multipart/form-data)
               ▼
┌─────────────────────────────┐
│  FastAPI AI Engine (Render) │
│  OpenCV Weather Restoration │
│  + YOLOv8s (ONNX Runtime)   │
└─────────────────────────────┘
```

1. **Web Dashboard (`weathershield-frontend`):** Drag-and-drop image uploader with instant preview and a responsive split-screen HTML5 Canvas that scales bounding boxes proportionally to any viewport size.
2. **Backend Gateway (`weathershield-backend`):** Validates and uploads images (up to 10 MB) directly from memory to Cloudinary, forwards images to the AI Engine with timeout & error handling (falling back to mock data when `AI_SERVICE_URL` is unset), logs every analysis to MongoDB Atlas, and exposes aggregated metrics.
3. **AI Engine (`weathershield-ai`):** FastAPI service combining OpenCV weather restoration with a fine-tuned YOLOv8s model exported to ONNX Runtime (CPU), optimized to fit within Render's 512 MB free tier. See full AI documentation in [`weathershield-ai/README.md`](weathershield-ai/README.md).

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS v4, Axios, HTML5 Canvas |
| **Backend Gateway** | Node.js, Express 5, TypeScript, Multer (`memoryStorage`), Axios |
| **Security & Reliability** | `helmet`, `express-rate-limit`, dynamic CORS, `trust proxy`, 502/503/504 upstream handling |
| **Storage & Database** | Cloudinary (cloud image storage), MongoDB Atlas + Mongoose (`AnalysisLog`) |
| **AI Engine** | Python, FastAPI, OpenCV, YOLOv8s fine-tuned on BDD100K, ONNX Runtime (CPU), Docker |
| **Deployment** | Vercel (Frontend), Render (Backend + AI Service) |

---

## Project Structure

```text
weathershield-perception/
├── weathershield-frontend/           # React + Vite dashboard
│   ├── .env.example
│   └── src/
│       ├── components/               # Navbar, SplitDashboard, ImageUploader, BoundingBoxCanvas
│       └── types/                    # Shared TypeScript interfaces (detection.ts)
├── weathershield-backend/            # Express + TypeScript API gateway
│   ├── .env.example
│   └── src/
│       ├── controller/               # detectionController.ts, metricsController.ts
│       ├── models/                   # AnalysisLog.ts (Mongoose schema)
│       ├── services/                 # cloudinaryService.ts, aiService.ts
│       └── index.ts                  # Express app, middleware, routes
├── weathershield-ai/                 # FastAPI + OpenCV + YOLOv8s (ONNX) service
│   ├── README.md                     # Detailed AI Engine docs, config & tests
│   ├── main.py                       # FastAPI endpoints (/health, /predict)
│   ├── image_enhancer.py             # Weather restoration (CLAHE, DCP dehazing, bilateral)
│   ├── detector.py & yolo_onnx.py    # ONNX Runtime inference + NMS
│   ├── models/                       # best.onnx, best.pt
│   ├── training/                     # Training notebook, eval script & plots
│   ├── tests/                        # pytest unit & API tests
│   └── Dockerfile
└── README.md
```

---

## AI Engine Summary

> Full technical documentation, environment variables, and training artifacts are maintained in [`weathershield-ai/README.md`](weathershield-ai/README.md) and [`weathershield-ai/training/README.md`](weathershield-ai/training/README.md).

### Inference Pipeline

```text
image -> decode -> downscale (long side 640) -> weather enhancement -> letterbox -> YOLOv8s (ONNX) -> NMS -> JSON
                                     night: CLAHE on LAB L-channel
                                     fog:   Dark Channel Prior dehazing
                                     rain:  bilateral filter
                                     auto:  weather detected heuristically
```

### Model & Evaluation (BDD100K)

YOLOv8s fine-tuned on 2,000 BDD100K images (500 per condition: `clear`, `rain`, `fog`, `night`), 20 epochs, `imgsz=640`, exported to ONNX (`models/best.onnx`) with 0 px box difference vs. PyTorch at `IOU_THRESHOLD=0.5`.

| Test Set (Bad Weather) | Images | mAP50 |
|---|---|---|
| All (raw) | 213 | 0.415 |
| All (OpenCV enhanced) | 213 | 0.402 |
| Rain | 100 | 0.433 |
| Night | 100 | 0.409 |
| Fog | 13 | 0.331 |

### Runtime Footprint (Render Free: 0.1 CPU, 512 MB RAM)

- **Memory:** ~240 MB (no PyTorch at runtime)
- **Cold start:** ~55 s
- **`/predict` latency:** 6.5–7.7 s typical (~15 s worst case)

---

## API Overview

### Backend Gateway (`weathershield-backend`)

| Method & Path | Description |
|---|---|
| `GET /` | Health check (`test for server`) |
| `POST /upload` | Accepts `multipart/form-data` (`image`, max 10 MB), uploads to Cloudinary, returns `{ imageUrl, publicId, filename }` |
| `POST /api/v1/detect` | Accepts `{ imageUrl, weatherMode? }`, forwards to AI Service (or mock fallback), logs to MongoDB, returns `DetectionResponse` |
| `GET /api/v1/metrics` | Returns aggregated statistics (total analyses, average latency, detection counts) from MongoDB |

### AI Engine (`weathershield-ai`)

| Method & Path | Description |
|---|---|
| `GET /health` | Returns `200 {"status":"ok","model_loaded":true,"model":"best.onnx"}` or `503` while loading |
| `POST /predict` | Accepts `multipart/form-data` (`file`, `weather_mode`: `auto \| clear \| rain \| fog \| night`), returns detections with `[x1, y1, x2, y2]` boxes |

### Frontend ↔ Backend Data Contract

```ts
interface DetectionResponse {
  status: 'success' | 'error';
  processingTimeMs: number;
  detections: DetectionItem[];
  weatherType?: string;
}

interface DetectionItem {
  id: string;
  label: string; // 'car' | 'pedestrian' | 'rider' | 'traffic light'
  confidence: number;
  box: { x: number; y: number; width: number; height: number };
}
```

---

## Features & Roadmap

### Completed
- [x] Split-screen dashboard (Original vs. AI Detection) with drag-and-drop upload and instant preview
- [x] Responsive HTML5 Canvas bounding box overlay (auto-resizes with image aspect ratio)
- [x] Cloud image storage via Cloudinary (`multer.memoryStorage()`, 10 MB limit, image MIME validation)
- [x] Real AI inference pipeline (FastAPI + OpenCV weather restoration + YOLOv8s ONNX Runtime)
- [x] Backend-to-AI gateway with timeout handling (`65s`), upstream status mapping (`429`/`502`/`503`/`504`), and automatic mock fallback
- [x] MongoDB Atlas + Mongoose persistence (`AnalysisLog`) and `GET /api/v1/metrics` endpoint
- [x] Security hardening with `helmet`, `express-rate-limit` (60 req / 15 min on heavy routes), and dynamic CORS
- [x] Full cloud deployment (Frontend on Vercel, Backend & AI Service on Render)

### Future Enhancements
- [ ] Frontend metrics dashboard with Recharts (`GET /api/v1/metrics` visualization)
- [ ] Weather Mode selector UI (`Auto`, `Rain`, `Fog`, `Night`) and skeleton loading states

---

## Getting Started (Local Development)

**Prerequisites:** Node.js (v20+), npm, and Docker (optional, only if running the AI service locally instead of using the deployed Render URL).

### 1. Backend (`weathershield-backend`)

```bash
cd weathershield-backend
npm install
cp .env.example .env
# Fill in MONGODB_URI, CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET
# Optional: set AI_SERVICE_URL (leave empty to use built-in mock detection)
npm run dev
# Runs on http://localhost:5000
```

### 2. Frontend (`weathershield-frontend`)

```bash
cd weathershield-frontend
npm install
cp .env.example .env
# Default: VITE_API_URL=http://localhost:5000
npm run dev
# Runs on http://localhost:5173
```

### 3. AI Engine (Optional — local container)

You can point `AI_SERVICE_URL` directly to the live Render AI service, or run it locally with Docker:

```bash
cd weathershield-ai
docker build -t weathershield-ai .
docker run -p 7860:7860 weathershield-ai
# Then set AI_SERVICE_URL=http://localhost:7860 in weathershield-backend/.env
```

---

## License

Academic project — no license specified.
