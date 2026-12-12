import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, resolveProjectPath } from '../config.js';
import { TfidfVectorizer } from '../features/tfidf.js';
import { createRng, shuffled } from '../utils/random.js';

function softmax(values) {
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > max) max = values[i];
  }
  const exps = new Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    const e = Math.exp(values[i] - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i += 1) {
    exps[i] /= sum || 1;
  }
  return exps;
}

/**
 * Linear Support Vector Machine (One-vs-Rest, Hinge Loss, SGD) on TF-IDF features.
 */
export class LinearSvmModel {
  constructor(options = {}) {
    const config = loadConfig();
    const cfg = config.models.svm;
    this.name = 'svm';
    this.classes = options.classes || config.data.classes;
    this.learningRate = options.learningRate ?? cfg.learningRate;
    this.epochs = options.epochs ?? cfg.epochs;
    this.l2 = options.l2 ?? cfg.l2;
    this.seed = options.seed ?? config.seed;
    this.normalize = options.normalize ?? config.preprocessing.normalize;

    this.vectorizer = new TfidfVectorizer({
      ngramRange: options.ngramRange ?? config.features.ngramRange,
      minDf: options.minDf ?? config.features.minDf,
      maxFeatures: options.maxFeatures ?? config.features.maxFeatures,
      sublinearTf: options.sublinearTf ?? config.features.sublinearTf,
      normalize: this.normalize,
    });

    this.weights = []; // [numClasses][numFeatures]
    this.bias = new Float64Array(this.classes.length);
  }

  /**
   * Trains one binary linear SVM per class using SGD on hinge loss.
   */
  train(trainData, valData = []) {
    if (!trainData || trainData.length === 0) {
      throw new Error('Cannot train LinearSvmModel on empty trainData.');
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

    let finalHingeLoss = 0;

    for (let epoch = 0; epoch < this.epochs; epoch += 1) {
      // Gentle learning rate decay across epochs for stable convergence
      const lr = this.learningRate / (1 + 0.01 * epoch);
      const order = shuffled(indices, rng);
      let epochLoss = 0;

      for (let i = 0; i < order.length; i += 1) {
        const sampleIdx = order[i];
        const xSparse = X[sampleIdx];
        const trueClass = trainLabels[sampleIdx];
        if (trueClass < 0) continue;

        for (let c = 0; c < C; c += 1) {
          const yBin = c === trueClass ? 1 : -1;
          const wc = this.weights[c];

          let margin = this.bias[c];
          for (let k = 0; k < xSparse.length; k += 1) {
            const [featIdx, val] = xSparse[k];
            margin += wc[featIdx] * val;
          }

          const hinge = Math.max(0, 1 - yBin * margin);
          epochLoss += hinge;

          if (yBin * margin < 1) {
            for (let k = 0; k < xSparse.length; k += 1) {
              const [featIdx, val] = xSparse[k];
              wc[featIdx] = (1 - lr * this.l2) * wc[featIdx] + lr * yBin * val;
            }
            this.bias[c] += lr * yBin;
          } else {
            for (let k = 0; k < xSparse.length; k += 1) {
              const [featIdx] = xSparse[k];
              wc[featIdx] *= 1 - lr * this.l2;
            }
          }
        }
      }

      // Epoch-level L2 regularization over full weight vectors
      const decay = Math.max(0, 1 - lr * this.l2);
      for (let c = 0; c < C; c += 1) {
        const wc = this.weights[c];
        for (let j = 0; j < D; j += 1) {
          wc[j] *= decay;
        }
      }

      finalHingeLoss = epochLoss / (X.length * C);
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
      trainLoss: Number(finalHingeLoss.toFixed(4)),
      valAccuracy: valAccuracy !== null ? Number(valAccuracy.toFixed(4)) : null,
    };
  }

  /**
   * Predicts sentiment labels using max One-vs-Rest decision margin and converts
   * margins via softmax for a normalized confidence score.
   */
  predict(texts, options = {}) {
    const C = this.classes.length;
    const preprocessOpts =
      options.normalize !== undefined ? { normalize: options.normalize } : null;
    const vectors = this.vectorizer.transform(texts, preprocessOpts);

    return vectors.map((xSparse) => {
      const margins = new Float64Array(C);
      for (let c = 0; c < C; c += 1) {
        let m = this.bias[c];
        const wc = this.weights[c];
        for (let k = 0; k < xSparse.length; k += 1) {
          const [featIdx, val] = xSparse[k];
          m += wc[featIdx] * val;
        }
        margins[c] = m;
      }

      let bestIdx = 0;
      for (let c = 1; c < C; c += 1) {
        if (margins[c] > margins[bestIdx]) bestIdx = c;
      }

      const probs = softmax(margins);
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
      seed: this.seed,
      vectorizer: this.vectorizer.toJSON(),
      weights: this.weights.map((w) => Array.from(w)),
      bias: Array.from(this.bias),
    };
    const filePath = path.join(dir, 'svm.json');
    fs.writeFileSync(filePath, JSON.stringify(payload), 'utf8');
    return filePath;
  }

  static load(modelsDir = 'models') {
    const filePath = path.join(resolveProjectPath(modelsDir), 'svm.json');
    if (!fs.existsSync(filePath)) return null;
    const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const model = new LinearSvmModel({
      classes: data.classes,
      normalize: data.normalize,
      learningRate: data.learningRate,
      epochs: data.epochs,
      l2: data.l2,
      seed: data.seed,
    });
    model.vectorizer = TfidfVectorizer.fromJSON(data.vectorizer);
    model.weights = data.weights.map((arr) => Float64Array.from(arr));
    model.bias = Float64Array.from(data.bias);
    return model;
  }
}
