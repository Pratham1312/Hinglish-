import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, resolveProjectPath } from '../config.js';
import { tokenize } from '../preprocess.js';

/**
 * Optional TensorFlow.js LSTM classifier:
 *   Embedding -> LSTM -> Dense(3, softmax)
 * Trained with early stopping on validation loss.
 */
export class LstmModel {
  constructor(options = {}) {
    const config = loadConfig();
    const cfg = config.models.lstm;
    this.name = 'lstm';
    this.classes = options.classes || config.data.classes;
    this.maxVocabSize = options.maxVocabSize ?? cfg.maxVocabSize;
    this.maxLen = options.maxLen ?? cfg.maxLen;
    this.embeddingDim = options.embeddingDim ?? cfg.embeddingDim;
    this.lstmUnits = options.lstmUnits ?? cfg.lstmUnits;
    this.dropout = options.dropout ?? cfg.dropout;
    this.learningRate = options.learningRate ?? cfg.learningRate;
    this.epochs = options.epochs ?? cfg.epochs;
    this.batchSize = options.batchSize ?? cfg.batchSize;
    this.patience = options.patience ?? cfg.patience;
    this.normalize = options.normalize ?? config.preprocessing.normalize;

    this.wordIndex = new Map([
      ['<pad>', 0],
      ['<unk>', 1],
    ]);
    this.tf = null;
    this.model = null;
  }

  async ensureTf() {
    if (!this.tf) {
      this.tf = await import('@tensorflow/tfjs');
    }
    return this.tf;
  }

  buildVocab(texts) {
    const counts = new Map();
    for (const text of texts) {
      const tokens = tokenize(text, { normalize: this.normalize });
      for (const tok of tokens) {
        counts.set(tok, (counts.get(tok) || 0) + 1);
      }
    }

    const sorted = Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, Math.max(0, this.maxVocabSize - 2));

    this.wordIndex = new Map([
      ['<pad>', 0],
      ['<unk>', 1],
    ]);
    let idx = 2;
    for (const [word] of sorted) {
      this.wordIndex.set(word, idx);
      idx += 1;
    }
  }

  encodeTexts(texts, overrideNormalize = null) {
    const norm = overrideNormalize ?? this.normalize;
    return texts.map((text) => {
      const tokens = tokenize(text, { normalize: norm });
      const seq = new Array(this.maxLen).fill(0);
      const limit = Math.min(tokens.length, this.maxLen);
      for (let i = 0; i < limit; i += 1) {
        seq[i] = this.wordIndex.get(tokens[i]) ?? 1;
      }
      return seq;
    });
  }

  async train(trainData, valData = []) {
    if (!trainData || trainData.length === 0) {
      throw new Error('Cannot train LstmModel on empty trainData.');
    }

    const tf = await this.ensureTf();

    const trainTexts = trainData.map((r) => r.text);
    this.buildVocab(trainTexts);
    const vocabSize = this.wordIndex.size;

    const xTrainArr = this.encodeTexts(trainTexts);
    const yTrainIdx = trainData.map((r) => this.classes.indexOf(r.label));

    const xTrain = tf.tensor2d(xTrainArr, [xTrainArr.length, this.maxLen], 'int32');
    const yTrainOneHot = tf.oneHot(tf.tensor1d(yTrainIdx, 'int32'), this.classes.length);

    let xVal = null;
    let yValOneHot = null;
    const hasVal = valData && valData.length > 0;
    if (hasVal) {
      const xValArr = this.encodeTexts(valData.map((r) => r.text));
      const yValIdx = valData.map((r) => this.classes.indexOf(r.label));
      xVal = tf.tensor2d(xValArr, [xValArr.length, this.maxLen], 'int32');
      yValOneHot = tf.oneHot(tf.tensor1d(yValIdx, 'int32'), this.classes.length);
    }

    const model = tf.sequential();
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: this.embeddingDim,
        inputLength: this.maxLen,
      })
    );
    model.add(
      tf.layers.lstm({
        units: this.lstmUnits,
        dropout: this.dropout,
      })
    );
    model.add(
      tf.layers.dense({
        units: this.classes.length,
        activation: 'softmax',
      })
    );

    model.compile({
      optimizer: tf.train.adam(this.learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    let bestLoss = Infinity;
    let bestWeights = null;
    let wait = 0;
    let epochsRan = 0;
    let finalTrainLoss = 0;
    let finalValAcc = null;

    for (let epoch = 0; epoch < this.epochs; epoch += 1) {
      const history = await model.fit(xTrain, yTrainOneHot, {
        epochs: 1,
        batchSize: Math.min(this.batchSize, xTrainArr.length),
        validationData: hasVal ? [xVal, yValOneHot] : undefined,
        shuffle: true,
        verbose: 0,
      });

      epochsRan = epoch + 1;
      finalTrainLoss = history.history.loss[0];
      const monitoredLoss = hasVal ? history.history.val_loss[0] : finalTrainLoss;
      if (hasVal && history.history.val_acc) {
        finalValAcc = history.history.val_acc[0];
      }

      if (monitoredLoss < bestLoss - 1e-4) {
        bestLoss = monitoredLoss;
        wait = 0;
        if (bestWeights) {
          bestWeights.forEach((w) => w.dispose());
        }
        bestWeights = model.getWeights().map((w) => w.clone());
      } else {
        wait += 1;
        if (wait >= this.patience) {
          break;
        }
      }
    }

    if (bestWeights) {
      model.setWeights(bestWeights);
      bestWeights.forEach((w) => w.dispose());
    }

    xTrain.dispose();
    yTrainOneHot.dispose();
    if (xVal) xVal.dispose();
    if (yValOneHot) yValOneHot.dispose();

    this.model = model;

    return {
      model: this.name,
      vocabSize,
      epochsRan,
      trainLoss: Number(finalTrainLoss.toFixed(4)),
      valAccuracy: finalValAcc !== null ? Number(finalValAcc.toFixed(4)) : null,
    };
  }

  async predict(texts, options = {}) {
    if (!this.model) {
      throw new Error('LstmModel is not trained or loaded.');
    }
    const tf = await this.ensureTf();
    const encoded = this.encodeTexts(texts, options.normalize ?? null);
    const xTensor = tf.tensor2d(encoded, [encoded.length, this.maxLen], 'int32');
    const probsTensor = this.model.predict(xTensor);
    const probsData = await probsTensor.array();
    xTensor.dispose();
    probsTensor.dispose();

    return probsData.map((probs) => {
      let bestIdx = 0;
      for (let c = 1; c < probs.length; c += 1) {
        if (probs[c] > probs[bestIdx]) bestIdx = c;
      }
      const scores = {};
      for (let c = 0; c < this.classes.length; c += 1) {
        scores[this.classes[c]] = Number(probs[c].toFixed(4));
      }
      return {
        label: this.classes[bestIdx],
        confidence: Number(probs[bestIdx].toFixed(4)),
        scores,
      };
    });
  }

  async save(modelsDir = 'models') {
    if (!this.model) {
      throw new Error('Cannot save LstmModel before training.');
    }
    const dir = path.join(resolveProjectPath(modelsDir), 'lstm');
    fs.mkdirSync(dir, { recursive: true });

    await this.model.save({
      save: async (modelArtifacts) => {
        const weightBuffer = Buffer.isBuffer(modelArtifacts.weightData)
          ? modelArtifacts.weightData
          : Buffer.from(modelArtifacts.weightData);
        fs.writeFileSync(path.join(dir, 'weights.bin'), weightBuffer);
        fs.writeFileSync(
          path.join(dir, 'artifacts.json'),
          JSON.stringify({
            modelTopology: modelArtifacts.modelTopology,
            weightSpecs: modelArtifacts.weightSpecs,
            format: modelArtifacts.format,
            generatedBy: modelArtifacts.generatedBy,
            convertedBy: modelArtifacts.convertedBy,
          }),
          'utf8'
        );
        return {
          modelArtifactsInfo: {
            dateSaved: new Date(),
            modelTopologyType: 'JSON',
          },
        };
      },
    });

    fs.writeFileSync(
      path.join(dir, 'meta.json'),
      JSON.stringify({
        classes: this.classes,
        maxVocabSize: this.maxVocabSize,
        maxLen: this.maxLen,
        embeddingDim: this.embeddingDim,
        lstmUnits: this.lstmUnits,
        dropout: this.dropout,
        learningRate: this.learningRate,
        epochs: this.epochs,
        batchSize: this.batchSize,
        patience: this.patience,
        normalize: this.normalize,
        wordIndex: Array.from(this.wordIndex.entries()),
      }),
      'utf8'
    );

    return dir;
  }

  static async load(modelsDir = 'models') {
    const dir = path.join(resolveProjectPath(modelsDir), 'lstm');
    const metaPath = path.join(dir, 'meta.json');
    const artifactsPath = path.join(dir, 'artifacts.json');
    const weightsPath = path.join(dir, 'weights.bin');

    if (
      !fs.existsSync(metaPath) ||
      !fs.existsSync(artifactsPath) ||
      !fs.existsSync(weightsPath)
    ) {
      return null;
    }

    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
    const artifacts = JSON.parse(fs.readFileSync(artifactsPath, 'utf8'));
    const weightsBuf = fs.readFileSync(weightsPath);

    const instance = new LstmModel({
      classes: meta.classes,
      maxVocabSize: meta.maxVocabSize,
      maxLen: meta.maxLen,
      embeddingDim: meta.embeddingDim,
      lstmUnits: meta.lstmUnits,
      dropout: meta.dropout,
      learningRate: meta.learningRate,
      epochs: meta.epochs,
      batchSize: meta.batchSize,
      patience: meta.patience,
      normalize: meta.normalize,
    });
    instance.wordIndex = new Map(meta.wordIndex);

    const tf = await instance.ensureTf();
    const weightArrayBuffer = weightsBuf.buffer.slice(
      weightsBuf.byteOffset,
      weightsBuf.byteOffset + weightsBuf.byteLength
    );

    instance.model = await tf.loadLayersModel({
      load: async () => ({
        modelTopology: artifacts.modelTopology,
        weightSpecs: artifacts.weightSpecs,
        weightData: weightArrayBuffer,
      }),
    });

    return instance;
  }
}
