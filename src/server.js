import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { loadConfig, resolveProjectPath } from './config.js';
import {
  loadAndCleanDataset,
  loadSplits,
  resolveDatasetPath,
  saveSplits,
  stratifiedSplit,
} from './data.js';
import { preprocessText } from './preprocess.js';
import { LogisticRegressionModel } from './models/logreg.js';
import { LinearSvmModel } from './models/svm.js';
import { LstmModel } from './models/lstm.js';
import { TransformerModel, isTransformerCached } from './models/transformer.js';

const config = loadConfig();
const app = express();
const PORT = Number(process.env.PORT || config.server.port || 3000);

app.use(express.json());
app.use(express.static(resolveProjectPath('public')));

// Lazy-load and cache available models in memory
let cachedModels = null;

function ensureBaselineModelsExist() {
  const trainCsv = path.join(resolveProjectPath(config.data.splitsDir), 'train.csv');
  if (!fs.existsSync(trainCsv)) {
    const datasetPath = resolveDatasetPath(null, config);
    const { rows } = loadAndCleanDataset(datasetPath, config);
    const splits = stratifiedSplit(
      rows,
      config.data.splitRatios,
      config.seed,
      config.data.classes
    );
    saveSplits(splits, config.data.splitsDir, {
      sourceFile: path.basename(datasetPath),
      seed: config.seed,
    });
  }

  const { train, val } = loadSplits(config.data.splitsDir, config);
  const logreg = new LogisticRegressionModel();
  logreg.train(train, val);
  logreg.save(config.models.dir);

  const svm = new LinearSvmModel();
  svm.train(train, val);
  svm.save(config.models.dir);

  return { logreg, svm };
}

async function getLoadedModels() {
  if (cachedModels) return cachedModels;

  const models = [];
  let logreg = LogisticRegressionModel.load(config.models.dir);
  let svm = LinearSvmModel.load(config.models.dir);

  if (!logreg && !svm) {
    console.log('No saved baseline models found; training LogReg and SVM on startup...');
    ({ logreg, svm } = ensureBaselineModelsExist());
  }

  if (logreg) models.push({ name: 'logreg', instance: logreg });
  if (svm) models.push({ name: 'svm', instance: svm });

  const lstm = await LstmModel.load(config.models.dir);
  if (lstm) models.push({ name: 'lstm', instance: lstm });

  const transformer = new TransformerModel();
  if (isTransformerCached(transformer.modelId, transformer.cacheDir)) {
    models.push({ name: 'transformer', instance: transformer });
  }

  cachedModels = models;
  return cachedModels;
}

app.get('/api/health', async (_req, res) => {
  try {
    const models = await getLoadedModels();
    res.json({
      status: 'ok',
      loadedModels: models.map((m) => m.name),
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/predict', async (req, res) => {
  try {
    const rawText = req.body?.text;
    if (typeof rawText !== 'string' || rawText.trim().length === 0) {
      return res.status(400).json({
        error: 'Please enter a non-empty Hinglish sentence to analyze.',
      });
    }

    const text = rawText.trim();
    const cleaned = preprocessText(text, { normalize: config.preprocessing.normalize });
    const models = await getLoadedModels();

    if (models.length === 0) {
      return res.status(503).json({
        error: 'No trained models found. Run `npm run prepare && npm run train` first.',
      });
    }

    const predictions = [];
    for (const { name, instance } of models) {
      try {
        const [pred] = await instance.predict([text]);
        predictions.push({
          model: name,
          label: pred.label,
          confidence: pred.confidence,
        });
      } catch (err) {
        predictions.push({
          model: name,
          label: 'Error',
          confidence: 0,
          error: err.message,
        });
      }
    }

    return res.json({
      text,
      cleaned,
      predictions,
    });
  } catch (err) {
    return res.status(500).json({ error: err.message || 'Internal server error' });
  }
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(resolveProjectPath('public'), 'index.html'));
});

export function startServer(port = PORT) {
  return app.listen(port, () => {
    console.log(`Hinglish Sentiment Web Demo listening at http://localhost:${port}`);
  });
}

if (
  process.argv[1] &&
  (import.meta.url === `file://${path.resolve(process.argv[1]).replace(/\\/g, '/')}` ||
    process.argv[1].endsWith('server.js'))
) {
  startServer();
}

export default app;
