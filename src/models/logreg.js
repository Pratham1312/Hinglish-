import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, resolveProjectPath } from '../config.js';
import { TfidfVectorizer } from '../features/tfidf.js';
import { createRng, shuffled } from '../utils/random.js';

function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > max) max = logits[i];
  }
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i += 1) {
    exps[i] /= sum || 1;
  }
  return exps;
}

/**
 * Multinomial Logistic Regression (Softmax Regression) on TF-IDF features.
 */
export class LogisticRegressionModel {
  constructor(options = {}) {
    const config = loadConfig();
    const cfg = config.models.logreg;
    this.name = 'logreg';
    this.classes = options.classes || config.data.classes;
    this.learningRate = options.learningRate ?? cfg.learningRate;
    this.epochs = options.epochs ?? cfg.epochs;
    this.l2 = options.l2 ?? cfg.l2;
    this.batchSize = options.batchSize ?? cfg.batchSize;
    this.seed = options.seed ?? config.seed;
    this.normalize = options.normalize ?? config.preprocessing.normalize;

    this.vectorizer = new TfidfVectorizer({
      ngramRange: options.ngramRange ?? config.features.ngramRange,
      minDf: options.minDf ?? config.features.minDf,
      maxFeatures: options.maxFeatures ?? config.features.maxFeatures,
      sublinearTf: options.sublinearTf ?? config.features.sublinearTf,
      normalize: this.normalize,
    });

    this.weights = []; // Array<Float64Array> of shape [numClasses][numFeatures]
    this.bias = new Float64Array(this.classes.length);
  }

  /**
   * Trains multinomial logistic regression using mini-batch SGD on TF-IDF features
   * fitted strictly on `trainData`.
   */
  train(trainData, valData = []) {
    if (!trainData || trainData.length === 0) {
      throw new Error('Cannot train LogisticRegressionModel on empty trainData.');
    }

    const trainTexts = trainData.map((r) => r.text);
    const trainLabels = trainData.map((r) => this.classes.indexOf(r.label));
    const X = this.vectorizer.fitTransform(trainTexts);
    const D = this.vectorizer.numFeatures;
    const C = this.classes.length;

    this.weights = Array.from({ length: C }, () => new Float64Array(D));
    this.bias = new Float64Array(C);

    const rng = createRng(this.seed);
    const indices = Array.from({ length: X.length }, (_, i) => i);

    let finalLoss = 0;

    for (let epoch = 0; epoch < this.epochs; epoch += 1) {
      const order = shuffled(indices, rng);
      let epochLoss = 0;

      for (let start = 0; start < order.length; start += this.batchSize) {
        const end = Math.min(start + this.batchSize, order.length);
        const batchLen = end - start;

        const gradB = new Float64Array(C);
        const gradW = Array.from({ length: C }, () => new Map());

        for (let bIdx = start; bIdx < end; bIdx += 1) {
          const sampleIdx = order[bIdx];
          const xSparse = X[sampleIdx];
          const yTrue = trainLabels[sampleIdx];
          if (yTrue < 0) continue;

          const logits = new Float64Array(C);
          for (let c = 0; c < C; c += 1) {
            let z = this.bias[c];
            const wc = this.weights[c];
            for (let k = 0; k < xSparse.length; k += 1) {
              const [featIdx, val] = xSparse[k];
              z += wc[featIdx] * val;
            }
            logits[c] = z;
          }

          const probs = softmax(logits);
          epochLoss -= Math.log(Math.max(probs[yTrue], 1e-12));

          for (let c = 0; c < C; c += 1) {
            const diff = probs[c] - (c === yTrue ? 1 : 0);
            gradB[c] += diff;
            const gMap = gradW[c];
            for (let k = 0; k < xSparse.length; k += 1) {
              const [featIdx, val] = xSparse[k];
              gMap.set(featIdx, (gMap.get(featIdx) || 0) + diff * val);
            }
          }
        }

        // Parameter update
        for (let c = 0; c < C; c += 1) {
          this.bias[c] -= this.learningRate * (gradB[c] / batchLen);
          const wc = this.weights[c];
          for (const [featIdx, gVal] of gradW[c].entries()) {
            wc[featIdx] -=
              this.learningRate * (gVal / batchLen + this.l2 * wc[featIdx]);
          }
        }
      }

      // Light epoch-level L2 decay on all weights
      const decay = Math.max(0, 1 - this.learningRate * this.l2);
      for (let c = 0; c < C; c += 1) {
        const wc = this.weights[c];
        for (let j = 0; j < D; j += 1) {
          wc[j] *= decay;
        }
      }

      finalLoss = epochLoss / X.length;
    }

    let valAccuracy = null;
    if (valData && valData.length > 0) {
      const preds = this.predict(valData.map((r) => r.text));
      let correct = 0;
      for (let i = 0; i < valData.length; i += 1) {
        if (preds[i].label === valData[i].label) correct += 1;
      }
      valAccuracy = correct / valData.length;
    }

    return {
      model: this.name,
      vocabSize: D,
      epochs: this.epochs,
      trainLoss: Number(finalLoss.toFixed(4)),
      valAccuracy: valAccuracy !== null ? Number(valAccuracy.toFixed(4)) : null,
    };
  }

  /**
   * Predicts sentiment labels and softmax probabilities for an array of texts.
   */
  predict(texts, options = {}) {
    const C = this.classes.length;
    const preprocessOpts =
      options.normalize !== undefined ? { normalize: options.normalize } : null;
    const vectors = this.vectorizer.transform(texts, preprocessOpts);

    return vectors.map((xSparse) => {
      const logits = new Float64Array(C);
      for (let c = 0; c < C; c += 1) {
        let z = this.bias[c];
        const wc = this.weights[c];
        for (let k = 0; k < xSparse.length; k += 1) {
          const [featIdx, val] = xSparse[k];
          z += wc[featIdx] * val;
        }
        logits[c] = z;
      }

      const probs = softmax(logits);
      let bestIdx = 0;
      for (let c = 1; c < C; c += 1) {
        if (probs[c] > probs[bestIdx]) bestIdx = c;
      }

      const scores = {};
      for (let c = 0; c < C; c += 1) {
        scores[this.classes[c]] = Number(probs[c].toFixed(4));
      }

      return {
        label: this.classes[bestIdx],
        confidence: Number(probs[bestIdx].toFixed(4)),
        scores,
      };
    });
  }

  save(modelsDir = 'models') {
    const dir = resolveProjectPath(modelsDir);
    fs.mkdirSync(dir, { recursive: true });
    const payload = {
      name: this.name,
      classes: this.classes,
      normalize: this.normalize,
      learningRate: this.learningRate,
      epochs: this.epochs,
      l2: this.l2,
      batchSize: this.batchSize,
      seed: this.seed,
      vectorizer: this.vectorizer.toJSON(),
      weights: this.weights.map((w) => Array.from(w)),
      bias: Array.from(this.bias),
    };
    const filePath = path.join(dir, 'logreg.json');
    fs.writeFileSync(filePath, JSON.stringify(payload), 'utf8');
    return filePath;
  }

  static load(modelsDir = 'models') {
    const filePath = path.join(resolveProjectPath(modelsDir), 'logreg.json');
    if (!fs.existsSync(filePath)) return null;
    const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const model = new LogisticRegressionModel({
      classes: data.classes,
      normalize: data.normalize,
      learningRate: data.learningRate,
      epochs: data.epochs,
      l2: data.l2,
      batchSize: data.batchSize,
      seed: data.seed,
    });
    model.vectorizer = TfidfVectorizer.fromJSON(data.vectorizer);
    model.weights = data.weights.map((arr) => Float64Array.from(arr));
    model.bias = Float64Array.from(data.bias);
    return model;
  }
}
