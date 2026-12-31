import express, { Request, Response } from 'express';
import path from 'path';
import fs from 'fs';
import dns from 'dns/promises';
import net from 'net';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI, Type } from '@google/genai';
import { db } from './src/server/db.ts';
import {
  getOrTrainModel,
  getModelPublicSummary,
  trainMsCnnModel,
  refreshCachedModel,
  predictFromImageBuffer,
  decodeImageBuffer,
  TRAINING_IMG_DIR,
} from './src/server/mscnnModel.ts';
import { TAXONOMY_LABELS, TrainingDishItem } from './src/server/mscnnDataset.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

app.use(express.json({ limit: '30mb' }));
app.use(express.urlencoded({ extended: true, limit: '30mb' }));

// Initialize Google GenAI client if API key is present
let ai: GoogleGenAI | null = null;
if (process.env.GEMINI_API_KEY) {
  ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// API Health / Status endpoint
app.get('/api/health', (_req: Request, res: Response) => {
  res.json({
    status: 'ok',
    hasGeminiKey: !!process.env.GEMINI_API_KEY,
    database: 'connected',
    timestamp: new Date().toISOString(),
  });
});

// Database API: Classification history records
app.get('/api/history', (_req: Request, res: Response) => {
  try {
    const history = db.getHistory();
    res.json(history);
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to retrieve history records', details: err.message });
  }
});

app.post('/api/history', (req: Request, res: Response) => {
  try {
    const { dishName, cuisine, timestamp, crispiness, umami, bakedOrFried, vegetarian, proteinDensity, topAttribute, confidenceThreshold } = req.body;
    if (!dishName) {
      return res.status(400).json({ error: 'dishName is required' });
    }
    const record = db.addHistoryRecord({
      dishName,
      cuisine: cuisine || 'General Culinary',
      timestamp: timestamp || new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }),
      crispiness: crispiness ?? 80,
      umami: umami ?? 85,
      bakedOrFried: bakedOrFried ?? 90,
      vegetarian: vegetarian ?? 50,
      proteinDensity: proteinDensity ?? 70,
      topAttribute: topAttribute || 'Fine Textured',
      confidenceThreshold: confidenceThreshold ?? 0.50,
    });
    res.status(201).json(record);
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to save record to database', details: err.message });
  }
});

app.delete('/api/history', (_req: Request, res: Response) => {
  try {
    db.clearHistory();
    res.json({ message: 'History database cleared successfully' });
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to clear database', details: err.message });
  }
});

// Database API: Engine metrics and database status
app.get('/api/database/stats', (_req: Request, res: Response) => {
  try {
    const stats = db.getStats();
    res.json(stats);
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to retrieve database stats', details: err.message });
  }
});

// Database API: Custom uploaded food dishes
app.get('/api/dishes', (_req: Request, res: Response) => {
  try {
    const dishes = db.getCustomDishes();
    res.json(dishes);
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to retrieve custom dishes', details: err.message });
  }
});

app.post('/api/dishes', (req: Request, res: Response) => {
  try {
    const { name, cuisine, imageUrl, description } = req.body;
    if (!name || !imageUrl) {
      return res.status(400).json({ error: 'Name and imageUrl are required' });
    }
    const newDish = db.addCustomDish({
      name,
      cuisine: cuisine || 'Uploaded Dish',
      imageUrl,
      description: description || 'Custom food sample stored in database',
    });
    res.status(201).json(newDish);
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to save custom dish to database', details: err.message });
  }
});

// Security helper: block loopback, link-local, and private IP ranges when fetching external image URLs
function isBlockedIp(ip: string): boolean {
  if (net.isIPv4(ip)) {
    const parts = ip.split('.').map(Number);
    if (parts[0] === 0 || parts[0] === 10 || parts[0] === 127) return true;
    if (parts[0] === 169 && parts[1] === 254) return true;
    if (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31) return true;
    if (parts[0] === 192 && parts[1] === 168) return true;
    if (parts[0] >= 224) return true;
    return false;
  }
  const low = ip.toLowerCase();
  return (
    low === '::1' ||
    low === '::' ||
    low.startsWith('fc') ||
    low.startsWith('fd') ||
    low.startsWith('fe80') ||
    low.startsWith('::ffff:127.') ||
    low.startsWith('::ffff:10.') ||
    low.startsWith('::ffff:192.168.') ||
    low.startsWith('::ffff:169.254.')
  );
}

async function fetchSafePublicImage(rawUrl: string): Promise<Buffer> {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error('Only http and https image URLs are allowed');
  }
  const host = parsed.hostname.toLowerCase();
  if (host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.internal')) {
    throw new Error('Local or internal hostnames are not permitted');
  }
  if (net.isIP(host)) {
    if (isBlockedIp(host)) throw new Error('Private or loopback IP addresses are not permitted');
  } else {
    const lookup = await dns.lookup(host, { all: true });
    if (!lookup.length || lookup.some((entry) => isBlockedIp(entry.address))) {
      throw new Error('URL resolves to a disallowed network address');
    }
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const res = await fetch(parsed.toString(), {
      signal: controller.signal,
      redirect: 'error',
      headers: { Accept: 'image/jpeg,image/png,image/*;q=0.8' },
    });
    if (!res.ok) {
      throw new Error(`Image fetch returned HTTP ${res.status}`);
    }
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (!contentType.startsWith('image/jpeg') && !contentType.startsWith('image/jpg') && !contentType.startsWith('image/png')) {
      throw new Error('Remote URL must return a JPEG or PNG image');
    }
    const arrayBuf = await res.arrayBuffer();
    if (arrayBuf.byteLength > 5 * 1024 * 1024) {
      throw new Error('Image exceeds maximum allowed size of 5 MB');
    }
    return Buffer.from(arrayBuf);
  } finally {
    clearTimeout(timeout);
  }
}

// Helper: safely resolve a local image path confined to public/training-images/
function readLocalTrainingImage(localPath: string): Buffer | null {
  const cleanName = path.basename(localPath);
  if (!cleanName || cleanName !== path.basename(cleanName)) return null;
  const resolved = path.resolve(TRAINING_IMG_DIR, cleanName);
  if (!resolved.startsWith(TRAINING_IMG_DIR + path.sep)) return null;
  if (!fs.existsSync(resolved)) return null;
  return fs.readFileSync(resolved);
}

// Trained MS-CNN Model API: status, metrics, loss curve, and dataset manifest
app.get('/api/model/status', (_req: Request, res: Response) => {
  try {
    const model = getOrTrainModel();
    res.json(getModelPublicSummary(model));
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to load trained model status', details: err.message });
  }
});

// Trained MS-CNN Model API: trigger real retraining over all verified dataset images
app.post('/api/model/train', (req: Request, res: Response) => {
  try {
    const rawEpochs = Number(req.body?.epochs ?? 120);
    const rawLr = Number(req.body?.learningRate ?? 0.035);
    const epochs = Number.isFinite(rawEpochs) ? Math.max(20, Math.min(300, Math.round(rawEpochs))) : 120;
    const learningRate = Number.isFinite(rawLr) ? Math.max(0.005, Math.min(0.25, rawLr)) : 0.035;

    const trained = trainMsCnnModel({ epochs, learningRate });
    refreshCachedModel(trained);
    res.json(getModelPublicSummary(trained));
  } catch (err: any) {
    res.status(500).json({ error: 'Failed to train MS-CNN model', details: err.message });
  }
});

// Trained MS-CNN Model API: run real pixel-level inference using trained weights
app.post('/api/model/predict', (req: Request, res: Response) => {
  try {
    const { imageBase64, localPath, dishName } = req.body || {};
    let buffer: Buffer | null = null;

    if (typeof imageBase64 === 'string' && imageBase64.startsWith('data:image/')) {
      const base64Data = imageBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
      buffer = Buffer.from(base64Data, 'base64');
    } else if (typeof localPath === 'string' && localPath.startsWith('/training-images/')) {
      buffer = readLocalTrainingImage(localPath);
    }

    if (!buffer || buffer.length === 0) {
      return res.status(400).json({ error: 'Provide a valid base64 image or local training-images path' });
    }
    if (buffer.length > 10 * 1024 * 1024) {
      return res.status(400).json({ error: 'Image buffer exceeds 10 MB limit' });
    }

    const prediction = predictFromImageBuffer(buffer, typeof dishName === 'string' ? dishName.slice(0, 80) : undefined);
    res.json(prediction);
  } catch (err: any) {
    res.status(400).json({ error: 'Failed to run MS-CNN inference on image', details: err.message });
  }
});

// Trained MS-CNN Model API: add a new real labeled food image (URL or upload) and retrain
app.post('/api/model/add-training-sample', async (req: Request, res: Response) => {
  try {
    const { name, cuisine, imageUrl, imageBase64, labels } = req.body || {};
    const cleanName = typeof name === 'string' ? name.trim().slice(0, 80) : '';
    const cleanCuisine = typeof cuisine === 'string' ? cuisine.trim().slice(0, 40) : 'International';

    if (!cleanName) {
      return res.status(400).json({ error: 'Dish name is required' });
    }

    const validIds = new Set(TAXONOMY_LABELS.map((t) => t.id));
    const filteredLabels = Array.isArray(labels)
      ? Array.from(new Set(labels.filter((id): id is string => typeof id === 'string' && validIds.has(id))))
      : [];

    if (filteredLabels.length === 0) {
      return res.status(400).json({ error: 'Select at least one valid attribute label for training' });
    }

    let imgBuf: Buffer;
    let sourceType: 'User Upload' | 'Web URL' = 'User Upload';
    let sourceUrl = 'local-upload';

    if (typeof imageUrl === 'string' && imageUrl.trim()) {
      sourceType = 'Web URL';
      sourceUrl = imageUrl.trim();
      imgBuf = await fetchSafePublicImage(sourceUrl);
    } else if (typeof imageBase64 === 'string' && imageBase64.startsWith('data:image/')) {
      const base64Data = imageBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
      imgBuf = Buffer.from(base64Data, 'base64');
      if (imgBuf.length > 5 * 1024 * 1024) {
        return res.status(400).json({ error: 'Uploaded image exceeds 5 MB limit' });
      }
    } else {
      return res.status(400).json({ error: 'Provide either a public image URL or an uploaded JPEG/PNG image' });
    }

    // Verify image decodes cleanly
    decodeImageBuffer(imgBuf);

    const isPng = imgBuf.length > 8 && imgBuf[0] === 0x89 && imgBuf[1] === 0x50;
    const ext = isPng ? 'png' : 'jpg';
    const slug = cleanName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 32) || 'dish';
    const id = `custom-${Date.now()}`;
    const filename = `${id}-${slug}.${ext}`;

    fs.mkdirSync(TRAINING_IMG_DIR, { recursive: true });
    const dest = path.resolve(TRAINING_IMG_DIR, filename);
    if (!dest.startsWith(TRAINING_IMG_DIR + path.sep)) {
      return res.status(400).json({ error: 'Invalid filename path' });
    }
    fs.writeFileSync(dest, imgBuf);

    const has = (lblId: string) => filteredLabels.includes(lblId);
    const sensory: [number, number, number, number, number, number] = [
      has('tex_crispy') || has('tex_flaky') ? 85 : 35,
      has('flav_umami') ? 88 : 48,
      has('flav_sweet') ? 82 : 30,
      has('tex_soupy') ? 92 : has('cook_raw') ? 82 : 52,
      has('nut_lipid') || has('tex_creamy') ? 82 : 55,
      has('flav_herbal') || has('cook_raw') ? 86 : 52,
    ];

    const newItem: TrainingDishItem = {
      id,
      name: cleanName,
      cuisine: cleanCuisine,
      category: 'Custom',
      source: sourceType,
      sourceUrl,
      localPath: `/training-images/${filename}`,
      labels: filteredLabels,
      sensory,
    };

    const trained = trainMsCnnModel({ epochs: 120, learningRate: 0.035, extraItems: [newItem] });
    refreshCachedModel(trained);

    res.status(201).json({
      addedSample: newItem,
      model: getModelPublicSummary(trained),
    });
  } catch (err: any) {
    res.status(400).json({ error: 'Failed to add training sample', details: err.message });
  }
});

// Endpoint: Multi-scale food attribute analysis (trained MS-CNN or Gemini Vision when configured)
app.post('/api/analyze-food', async (req: Request, res: Response) => {
  try {
    const { imageBase64, localPath, mimeType = 'image/jpeg', dishName, engine } = req.body;

    if (!imageBase64 && !localPath && !dishName) {
      return res.status(400).json({ error: 'Either imageBase64, localPath, or dishName must be provided' });
    }

    // Use real trained local MS-CNN model when requested or when GEMINI_API_KEY is not configured
    if (engine === 'mscnn' || !ai || !process.env.GEMINI_API_KEY) {
      let buffer: Buffer | null = null;
      if (typeof imageBase64 === 'string' && imageBase64.startsWith('data:image/')) {
        buffer = Buffer.from(imageBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, ''), 'base64');
      } else if (typeof localPath === 'string' && localPath.startsWith('/training-images/')) {
        buffer = readLocalTrainingImage(localPath);
      } else if (typeof imageBase64 === 'string' && imageBase64.startsWith('/training-images/')) {
        buffer = readLocalTrainingImage(imageBase64);
      }
      if (!buffer) {
        return res.status(400).json({ error: 'Provide a valid uploaded image or local training image path for MS-CNN inference' });
      }
      const prediction = predictFromImageBuffer(buffer, typeof dishName === 'string' ? dishName : undefined);
      return res.json(prediction);
    }

    // Call Gemini 3.8 Flash with structured schema
    const prompt = `Analyze this food dish image through the lens of a Multi-Scale Convolutional Neural Network (MS-CNN) for fine-grained Food Attribute Classification (inspired by IBM Food-101 and FoodX-251 multi-attribute taxonomies).
Assess features at three spatial scales:
1. Micro-scale (fine receptive field: 3x3 / high-resolution spatial maps): Surface textures, crispness, glaze, crust crackle, seed flecks, sear marks.
2. Meso-scale (intermediate receptive field: 7x7 / mid-level semantic maps): Ingredient boundaries, sliced cuts of protein, noodle or grain structure, vegetable chunks, cheese melting.
3. Macro-scale (coarse receptive field: 15x15+ / global pooled maps): Dish geometry, plating style, soup vs dry dish, color harmony, culinary tradition.

Return realistic confidence scores (0.0 to 1.0) for the multi-label food attribute categories.`;

    const parts: any[] = [];
    if (imageBase64) {
      parts.push({
        inlineData: {
          mimeType,
          data: imageBase64.replace(/^data:image\/[a-z]+;base64,/, ''),
        },
      });
    }
    parts.push({ text: prompt });

    const response = await ai.models.generateContent({
      model: 'gemini-3.8-flash',
      contents: { parts },
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            identifiedDish: { type: Type.STRING },
            culinaryOrigin: { type: Type.STRING },
            scaleAnalysis: {
              type: Type.OBJECT,
              properties: {
                microScale: {
                  type: Type.OBJECT,
                  properties: {
                    receptiveField: { type: Type.STRING },
                    detectedFeatures: { type: Type.ARRAY, items: { type: Type.STRING } },
                    textureScore: { type: Type.NUMBER },
                    primaryTextualTexture: { type: Type.STRING },
                  },
                  required: ['receptiveField', 'detectedFeatures', 'textureScore', 'primaryTextualTexture'],
                },
                mesoScale: {
                  type: Type.OBJECT,
                  properties: {
                    receptiveField: { type: Type.STRING },
                    detectedIngredients: { type: Type.ARRAY, items: { type: Type.STRING } },
                    boundaryClarity: { type: Type.NUMBER },
                    componentCountEstimate: { type: Type.INTEGER },
                  },
                  required: ['receptiveField', 'detectedIngredients', 'boundaryClarity', 'componentCountEstimate'],
                },
                macroScale: {
                  type: Type.OBJECT,
                  properties: {
                    receptiveField: { type: Type.STRING },
                    dishContext: { type: Type.STRING },
                    presentationStyle: { type: Type.STRING },
                    temperatureEstimate: { type: Type.STRING },
                  },
                  required: ['receptiveField', 'dishContext', 'presentationStyle', 'temperatureEstimate'],
                },
              },
              required: ['microScale', 'mesoScale', 'macroScale'],
            },
            attributes: {
              type: Type.OBJECT,
              properties: {
                cookingState: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      attribute: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                    },
                    required: ['attribute', 'confidence'],
                  },
                },
                texture: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      attribute: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                    },
                    required: ['attribute', 'confidence'],
                  },
                },
                dietary: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      attribute: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                    },
                    required: ['attribute', 'confidence'],
                  },
                },
                tasteProfile: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      attribute: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                    },
                    required: ['attribute', 'confidence'],
                  },
                },
                nutritionProfile: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      attribute: { type: Type.STRING },
                      confidence: { type: Type.NUMBER },
                    },
                    required: ['attribute', 'confidence'],
                  },
                },
              },
              required: ['cookingState', 'texture', 'dietary', 'tasteProfile', 'nutritionProfile'],
            },
            gradCamAttentionPoints: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  xPercent: { type: Type.NUMBER },
                  yPercent: { type: Type.NUMBER },
                  weight: { type: Type.NUMBER },
                  reason: { type: Type.STRING },
                  scaleLevel: { type: Type.STRING },
                },
                required: ['xPercent', 'yPercent', 'weight', 'reason', 'scaleLevel'],
              },
            },
          },
          required: ['identifiedDish', 'culinaryOrigin', 'scaleAnalysis', 'attributes', 'gradCamAttentionPoints'],
        },
      },
    });

    const parsed = JSON.parse(response.text || '{}');
    return res.json(parsed);
  } catch (err: any) {
    console.error('Error analyzing food image:', err);
    return res.status(500).json({
      error: 'Failed to analyze food attributes with AI vision model',
      message: err.message || String(err),
    });
  }
});

// Setup dev server with Vite middlewares, or static serving in production
async function startServer() {
  const isDev = process.env.NODE_ENV !== 'production';

  if (isDev) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`FoodVision MS-CNN Server running on http://0.0.0.0:${PORT} [${isDev ? 'development' : 'production'}]`);
  });
}

startServer().catch((err) => {
  console.error('Server boot failed:', err);
  process.exit(1);
});
