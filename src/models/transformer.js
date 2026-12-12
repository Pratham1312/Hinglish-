import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, resolveProjectPath } from '../config.js';
import { preprocessText } from '../preprocess.js';

/**
 * Recursively checks whether a directory contains at least one `.onnx` model file.
 */
function hasOnnxFile(dir) {
  if (!fs.existsSync(dir)) return false;
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory() && hasOnnxFile(full)) return true;
    if (entry.isFile() && entry.name.endsWith('.onnx')) return true;
  }
  return false;
}

/**
 * Checks whether the pretrained transformer model files exist in the local cache.
 */
export function isTransformerCached(
  modelId = loadConfig().models.transformer.modelId,
  cacheDir = loadConfig().models.transformer.cacheDir
) {
  const absCache = resolveProjectPath(cacheDir);
  const modelDir = path.join(absCache, ...modelId.split('/'));
  return hasOnnxFile(modelDir);
}

/**
 * Pretrained multilingual Transformer (XLM-RoBERTa) sentiment inference via
 * `@huggingface/transformers`. Zero-shot / off-the-shelf inference only;
 * fine-tuning is out of scope.
 */
export class TransformerModel {
  constructor(options = {}) {
    const config = loadConfig();
    const cfg = config.models.transformer;
    this.name = 'transformer';
    this.classes = options.classes || config.data.classes;
    this.modelId = options.modelId || cfg.modelId;
    this.dtype = options.dtype || cfg.dtype || 'q8';
    this.batchSize = options.batchSize ?? cfg.batchSize;
    this.cacheDir = resolveProjectPath(options.cacheDir || cfg.cacheDir);
    this.labelMapping = options.labelMapping || cfg.labelMapping;
    this.normalize = options.normalize ?? config.preprocessing.normalize;
    this.classifier = null;
  }

  /**
   * Documented no-op: the transformer is used strictly for pretrained inference.
   */
  async train() {
    return {
      model: this.name,
      modelId: this.modelId,
      note: 'Pretrained inference only (no fine-tuning).',
    };
  }

  /**
   * Loads the transformers.js text-classification pipeline with local caching.
   */
  async loadPipeline({ localFilesOnly = false } = {}) {
    if (this.classifier) return this.classifier;

    fs.mkdirSync(this.cacheDir, { recursive: true });
    const { pipeline, env } = await import('@huggingface/transformers');
    env.cacheDir = this.cacheDir;
    env.allowLocalModels = true;
    if (localFilesOnly) {
      env.allowRemoteModels = false;
    }

    this.classifier = await pipeline('text-classification', this.modelId, {
      dtype: this.dtype,
      local_files_only: localFilesOnly,
    });
    return this.classifier;
  }

  mapOutputLabel(rawLabel) {
    const key = String(rawLabel || '').trim().toLowerCase();
    if (this.labelMapping[key]) {
      return this.labelMapping[key];
    }
    if (key.includes('pos')) return 'Positive';
    if (key.includes('neg')) return 'Negative';
    if (key.includes('neu')) return 'Neutral';
    return 'Neutral';
  }

  /**
   * Runs batched transformer inference on `texts`.
   */
  async predict(texts, options = {}) {
    const clf = await this.loadPipeline({
      localFilesOnly: options.localFilesOnly ?? false,
    });
    const normFlag = options.normalize ?? this.normalize;
    const onProgress = options.onProgress;

    // Light cleanup (URLs/mentions) while keeping natural phrasing for XLM-R
    const prepared = texts.map((t) => preprocessText(t, { normalize: normFlag }));
    const results = [];

    for (let start = 0; start < prepared.length; start += this.batchSize) {
      const batch = prepared.slice(start, start + this.batchSize);
      const outputs = await clf(batch, { top_k: this.classes.length });

      for (const itemOutputs of outputs) {
        const scoreList = Array.isArray(itemOutputs) ? itemOutputs : [itemOutputs];
        const scores = Object.fromEntries(this.classes.map((c) => [c, 0]));

        let bestLabel = 'Neutral';
        let bestScore = -1;

        for (const entry of scoreList) {
          const mapped = this.mapOutputLabel(entry.label);
          const sc = Number(entry.score || 0);
          scores[mapped] = Number(Math.max(scores[mapped], sc).toFixed(4));
          if (sc > bestScore) {
            bestScore = sc;
            bestLabel = mapped;
          }
        }

        results.push({
          label: bestLabel,
          confidence: Number(Math.max(0, bestScore).toFixed(4)),
          scores,
        });
      }

      if (typeof onProgress === 'function') {
        onProgress(Math.min(start + batch.length, prepared.length), prepared.length);
      }
    }

    return results;
  }
}
