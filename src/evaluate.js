import fs from 'node:fs';
import path from 'node:path';
import { resolveProjectPath } from './config.js';
import { preprocessText } from './preprocess.js';
import { stringifyCsv } from './utils/csv.js';

/**
 * Computes accuracy, macro/weighted metrics, per-class P/R/F1, and a 3x3
 * confusion matrix given ground-truth labels and predicted labels.
 */
export function computeClassificationMetrics(
  yTrue,
  yPred,
  classes = ['Positive', 'Negative', 'Neutral']
) {
  if (yTrue.length !== yPred.length) {
    throw new Error('yTrue and yPred must have the same length.');
  }

  const C = classes.length;
  const classToIdx = new Map(classes.map((c, i) => [c, i]));
  const matrix = Array.from({ length: C }, () => new Array(C).fill(0));

  let correct = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const actualIdx = classToIdx.get(yTrue[i]);
    const predIdx = classToIdx.get(yPred[i]);
    if (actualIdx === undefined || predIdx === undefined) continue;
    matrix[actualIdx][predIdx] += 1;
    if (actualIdx === predIdx) correct += 1;
  }

  const total = yTrue.length;
  const accuracy = total > 0 ? correct / total : 0;

  const perClass = {};
  let sumP = 0;
  let sumR = 0;
  let sumF1 = 0;
  let weightedF1Sum = 0;

  for (let c = 0; c < C; c += 1) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;

    for (let r = 0; r < C; r += 1) {
      support += matrix[c][r];
      if (r !== c) {
        fn += matrix[c][r];
        fp += matrix[r][c];
      }
    }

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass[classes[c]] = {
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support,
    };

    sumP += precision;
    sumR += recall;
    sumF1 += f1;
    weightedF1Sum += f1 * support;
  }

  const macroPrecision = C > 0 ? sumP / C : 0;
  const macroRecall = C > 0 ? sumR / C : 0;
  const macroF1 = C > 0 ? sumF1 / C : 0;
  const weightedF1 = total > 0 ? weightedF1Sum / total : 0;

  return {
    accuracy: Number(accuracy.toFixed(4)),
    macroPrecision: Number(macroPrecision.toFixed(4)),
    macroRecall: Number(macroRecall.toFixed(4)),
    macroF1: Number(macroF1.toFixed(4)),
    weightedF1: Number(weightedF1.toFixed(4)),
    perClass,
    confusionMatrix: {
      labels: classes,
      matrix,
    },
    totalSamples: total,
  };
}

/**
 * Collects misclassified test rows for error analysis.
 */
export function extractErrors(testData, predictions, normalize = true) {
  const errors = [];
  for (let i = 0; i < testData.length; i += 1) {
    const actual = testData[i].label;
    const pred = predictions[i];
    if (pred.label !== actual) {
      errors.push({
        index: i,
        text: testData[i].text,
        cleaned: preprocessText(testData[i].text, { normalize }),
        actual,
        predicted: pred.label,
        confidence: pred.confidence,
      });
    }
  }
  return errors;
}

/**
 * Evaluates a single model on `testData`, saving confusion_<model>.json and
 * errors_<model>.csv, and returning the metrics object.
 */
export async function evaluateModel(
  modelName,
  model,
  testData,
  { resultsDir = 'results', normalize = true, classes = ['Positive', 'Negative', 'Neutral'], onProgress = null } = {}
) {
  const texts = testData.map((r) => r.text);
  const yTrue = testData.map((r) => r.label);
  const predictions = await model.predict(texts, { normalize, onProgress });
  const yPred = predictions.map((p) => p.label);

  const metrics = computeClassificationMetrics(yTrue, yPred, classes);
  const errors = extractErrors(testData, predictions, normalize);

  const absResultsDir = resolveProjectPath(resultsDir);
  fs.mkdirSync(absResultsDir, { recursive: true });

  fs.writeFileSync(
    path.join(absResultsDir, `confusion_${modelName}.json`),
    JSON.stringify(
      {
        model: modelName,
        ...metrics.confusionMatrix,
      },
      null,
      2
    ),
    'utf8'
  );

  const errorCsv = stringifyCsv(
    ['index', 'text', 'cleaned', 'actual', 'predicted', 'confidence'],
    errors.map((e) => [e.index, e.text, e.cleaned, e.actual, e.predicted, e.confidence])
  );
  fs.writeFileSync(path.join(absResultsDir, `errors_${modelName}.csv`), errorCsv, 'utf8');

  return {
    model: modelName,
    ...metrics,
    errorCount: errors.length,
  };
}

/**
 * Saves combined comparison artifacts (`metrics.json` and `comparison.csv`).
 */
export function saveComparisonResults(
  modelResults,
  { resultsDir = 'results', config, splitSizes, normalize } = {}
) {
  const absResultsDir = resolveProjectPath(resultsDir);
  fs.mkdirSync(absResultsDir, { recursive: true });

  const payload = {
    timestamp: new Date().toISOString(),
    seed: config?.seed ?? 42,
    normalize,
    splitSizes,
    config,
    models: modelResults,
  };

  fs.writeFileSync(
    path.join(absResultsDir, 'metrics.json'),
    JSON.stringify(payload, null, 2),
    'utf8'
  );

  const csvRows = modelResults.map((m) => [
    m.model,
    m.macroF1,
    m.accuracy,
    m.macroPrecision,
    m.macroRecall,
    m.weightedF1,
    m.perClass?.Positive?.f1 ?? '',
    m.perClass?.Negative?.f1 ?? '',
    m.perClass?.Neutral?.f1 ?? '',
    m.errorCount ?? '',
  ]);

  const csvText = stringifyCsv(
    [
      'model',
      'macro_f1',
      'accuracy',
      'macro_precision',
      'macro_recall',
      'weighted_f1',
      'positive_f1',
      'negative_f1',
      'neutral_f1',
      'errors',
    ],
    csvRows
  );
  fs.writeFileSync(path.join(absResultsDir, 'comparison.csv'), csvText, 'utf8');
}

/**
 * Prints a formatted comparison table with models as rows and Macro-F1 emphasized.
 */
export function printComparisonTable(modelResults) {
  if (!modelResults || modelResults.length === 0) {
    console.log('No model results to display.');
    return;
  }

  const pad = (val, width) => String(val).padEnd(width, ' ');
  const fmt = (n) => (typeof n === 'number' ? n.toFixed(4) : String(n));

  console.log('\n=== Model Comparison (Held-Out Test Split) ===');
  const header =
    `${pad('Model', 14)} | ${pad('*Macro-F1*', 10)} | ${pad('Accuracy', 8)} | ` +
    `${pad('Macro-P', 8)} | ${pad('Macro-R', 8)} | ${pad('Weighted-F1', 11)} | Errors`;
  console.log(header);
  console.log('-'.repeat(header.length));

  for (const m of modelResults) {
    console.log(
      `${pad(m.model, 14)} | ${pad(fmt(m.macroF1), 10)} | ${pad(fmt(m.accuracy), 8)} | ` +
        `${pad(fmt(m.macroPrecision), 8)} | ${pad(fmt(m.macroRecall), 8)} | ` +
        `${pad(fmt(m.weightedF1), 11)} | ${m.errorCount}/${m.totalSamples}`
    );
  }
}
