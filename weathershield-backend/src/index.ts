import 'dotenv/config';
import dns from 'dns';
import express from 'express';
import cors from 'cors';
import helmet from 'helmet';
import rateLimit from 'express-rate-limit';
import multer from 'multer';
import mongoose from 'mongoose';
import { detectImage } from './controller/detectionController';
import { getMetrics } from './controller/metricsController';
import {
  isCloudinaryConfigured,
  uploadImageBuffer,
} from './services/cloudinaryService';

// Force reliable DNS servers — fixes mongodb+srv:// resolution issues on some networks
dns.setServers(['8.8.8.8', '1.1.1.1']);

const app = express();
const port = process.env.PORT || 5000;

// Render runs behind a reverse proxy; required for accurate client IP in rate-limit
app.set('trust proxy', 1);

const mongoUri = process.env.MONGODB_URI;
if (!mongoUri) {
  console.error('Missing MONGODB_URI in .env');
  process.exit(1);
}

mongoose
  .connect(mongoUri)
  .then(() => {
    console.log('MongoDB connected successfully!');
  })
  .catch((error) => {
    console.error('MongoDB connection failed:', error.message);
    process.exit(1);
  });

const allowedOrigins = (process.env.FRONTEND_URL || 'http://localhost:5173')
  .split(',')
  .map((origin) => origin.trim().replace(/\/$/, ''));

app.use(helmet());
app.use(
  cors({
    origin: allowedOrigins,
  })
);
app.use(express.json());

const heavyRouteLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  limit: 60,
  standardHeaders: 'draft-8',
  legacyHeaders: false,
  message: { message: 'Too many requests, please try again later.' },
});

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (!file.mimetype.startsWith('image/')) {
      cb(new Error('Only image files are allowed'));
      return;
    }
    cb(null, true);
  },
});

app.get('/', (_req, res) => {
  res.status(200).send('test for server');
});

app.post('/upload', heavyRouteLimiter, (req, res) => {
  upload.single('image')(req, res, async (err) => {
    if (err instanceof multer.MulterError) {
      const message =
        err.code === 'LIMIT_FILE_SIZE' ? 'File too large (max 10MB)' : err.message;
      res.status(400).json({ message });
      return;
    }

    if (err) {
      res.status(400).json({
        message: err instanceof Error ? err.message : 'Upload failed',
      });
      return;
    }

    if (!req.file) {
      res.status(400).json({ message: 'No image file provided' });
      return;
    }

    if (!isCloudinaryConfigured()) {
      res.status(500).json({
        message: 'Cloudinary is not configured in environment variables',
      });
      return;
    }

    try {
      const result = await uploadImageBuffer(req.file.buffer);
      res.status(200).json({
        msg: 'Success!',
        imageUrl: result.secureUrl,
        publicId: result.publicId,
        filename: result.secureUrl,
      });
    } catch (uploadErr) {
      console.error('Cloudinary upload error:', uploadErr);
      res.status(502).json({
        message: 'Failed to upload image to Cloudinary',
      });
    }
  });
});

app.post('/api/v1/detect', heavyRouteLimiter, detectImage);
app.get('/api/v1/metrics', getMetrics);

app.use((err: unknown, _req: express.Request, res: express.Response, next: express.NextFunction) => {
  if (res.headersSent) {
    next(err);
    return;
  }

  console.error(err);
  res.status(500).json({
    message: err instanceof Error ? err.message : 'Internal server error',
  });
});

app.listen(port, () => {
  console.log(`Server is running on port ${port}`);
});
