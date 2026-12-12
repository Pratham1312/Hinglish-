import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { loadConfig, resolveProjectPath } from '../src/config.js';
import { loadAndCleanDataset, stratifiedSplit } from '../src/data.js';
import { preprocessText, tokenize } from '../src/preprocess.js';
import { LogisticRegressionModel } from '../src/models/logreg.js';
import { LinearSvmModel } from '../src/models/svm.js';
import { LstmModel } from '../src/models/lstm.js';
import { TransformerModel, isTransformerCached } from '../src/models/transformer.js';
import { computeClassificationMetrics, evaluateModel } from '../src/evaluate.js';

const config = loadConfig();
const VALID_CLASSES = new Set(config.data.classes);

test('TC1: dataset loads and text/label fields are detected', () => {
  const samplePath = resolveProjectPath('data/sample.csv');
  const result = loadAndCleanDataset(samplePath, config);

  assert.equal(result.hasTextField, true);
  assert.equal(result.hasLabelField, true);
  assert.ok(result.rows.length >= 50, 'Expected ~60 valid rows in sample.csv');
  assert.ok(result.stats.classDistribution.Positive > 0);
  assert.ok(result.stats.classDistribution.Negative > 0);
  assert.ok(result.stats.classDistribution.Neutral > 0);
});

test('TC2: missing, duplicate, and invalid rows are handled', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hinglish-tc2-'));
  const csvPath = path.join(tmpDir, 'dirty.csv');
  fs.writeFileSync(
    csvPath,
    [
      'text,label',
      '"movie bahut acchi thi",positive',
      '"",negative',
      '"no label here",',
      '"unknown sentiment",sarcastic',
      '"movie bahut acchi thi",positive',
      '"service bakwas hai",NEG',
      '"kal meeting hai",Neutral',
    ].join('\n'),
    'utf8'
  );

  try {
    const res = loadAndCleanDataset(csvPath, config);
    assert.equal(res.stats.totalRaw, 7);
    assert.equal(res.stats.missingText, 1);
    assert.equal(res.stats.missingLabel, 1);
    assert.equal(res.stats.invalidLabel, 1);
    assert.equal(res.stats.duplicates, 1);
    assert.equal(res.stats.validCount, 3);
    assert.deepEqual(
      res.rows.map((r) => r.label),
      ['Positive', 'Negative', 'Neutral']
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('TC3: preprocessing handles URLs, mentions, emojis, spelling variants, and negation', () => {
  const raw = 'Bro @Flipkart par ye film bohot accha nhi thi sooo sad 😭 https://t.co/xyz #Review';
  const cleanedNorm = preprocessText(raw, { normalize: true });
  const tokensNorm = tokenize(raw, { normalize: true });

  assert.ok(cleanedNorm.includes('<user>'), 'Should replace @mention with <user>');
  assert.ok(cleanedNorm.includes('<url>'), 'Should replace URL with <url>');
  assert.ok(tokensNorm.includes('review'), 'Should keep hashtag word without #');
  assert.ok(!cleanedNorm.includes('#'), 'Should strip # from hashtags');
  assert.ok(tokensNorm.includes('😭'), 'Should preserve emoji as standalone token');
  assert.ok(tokensNorm.includes('bahut'), 'Should normalize bohot -> bahut');
  assert.ok(tokensNorm.includes('acha'), 'Should normalize accha -> acha');
  assert.ok(tokensNorm.includes('nahi'), 'Should normalize nhi -> nahi and preserve negation');
  assert.ok(tokensNorm.includes('soo'), 'Should collapse repeated chars sooo -> soo');

  const cleanedRaw = preprocessText('bohot nhi sooo', { normalize: false });
  assert.equal(cleanedRaw, 'bohot nhi sooo', 'normalize=false should preserve raw variants');
});

test('TC4: LogReg and SVM train and output 3-class predictions', () => {
  const samplePath = resolveProjectPath('data/sample.csv');
  const { rows } = loadAndCleanDataset(samplePath, config);
  const splits = stratifiedSplit(rows, config.data.splitRatios, config.seed, config.data.classes);

  const logreg = new LogisticRegressionModel({ epochs: 80 });
  const lrInfo = logreg.train(splits.train, splits.val);
  assert.ok(lrInfo.vocabSize > 0);

  const svm = new LinearSvmModel({ epochs: 80 });
  const svmInfo = svm.train(splits.train, splits.val);
  assert.ok(svmInfo.vocabSize > 0);

  const inputs = ['movie bahut mast hai', 'ekdum bakwas service', 'kal office hai'];
  const lrPreds = logreg.predict(inputs);
  const svmPreds = svm.predict(inputs);

  assert.equal(lrPreds.length, 3);
  assert.equal(svmPreds.length, 3);
  for (const p of [...lrPreds, ...svmPreds]) {
    assert.ok(VALID_CLASSES.has(p.label), `Unexpected label: ${p.label}`);
    assert.ok(p.confidence >= 0 && p.confidence <= 1);
  }
});

test(
  'TC5: LSTM trains (skipped unless TEST_LSTM=1)',
  { skip: process.env.TEST_LSTM !== '1' ? 'Set TEST_LSTM=1 to run optional LSTM training test' : false },
  async () => {
    const samplePath = resolveProjectPath('data/sample.csv');
    const { rows } = loadAndCleanDataset(samplePath, config);
    const splits = stratifiedSplit(rows, config.data.splitRatios, config.seed, config.data.classes);

    const lstm = new LstmModel({ epochs: 3, patience: 2 });
    const info = await lstm.train(splits.train, splits.val);
    assert.ok(info.vocabSize > 2);
    const preds = await lstm.predict(['movie bahut acchi thi']);
    assert.ok(VALID_CLASSES.has(preds[0].label));
  }
);

test(
  'TC6: transformer returns one of the 3 labels (skipped if model is not cached)',
  {
    skip: !isTransformerCached()
      ? 'Pretrained transformer is not cached locally yet'
      : false,
  },
  async () => {
    const transformer = new TransformerModel();
    const preds = await transformer.predict(['kal ka match was amazing'], {
      localFilesOnly: true,
    });
    assert.equal(preds.length, 1);
    assert.ok(VALID_CLASSES.has(preds[0].label));
    assert.ok(preds[0].confidence >= 0 && preds[0].confidence <= 1);
  }
);

test('TC7: metrics and confusion matrix are generated on the shared test split', async () => {
  const samplePath = resolveProjectPath('data/sample.csv');
  const { rows } = loadAndCleanDataset(samplePath, config);
  const splits = stratifiedSplit(rows, config.data.splitRatios, config.seed, config.data.classes);

  const logreg = new LogisticRegressionModel({ epochs: 80 });
  logreg.train(splits.train, splits.val);

  const tmpResults = fs.mkdtempSync(path.join(os.tmpdir(), 'hinglish-tc7-'));
  try {
    const metrics = await evaluateModel('logreg', logreg, splits.test, {
      resultsDir: tmpResults,
      classes: config.data.classes,
    });

    assert.equal(metrics.totalSamples, splits.test.length);
    assert.equal(metrics.confusionMatrix.matrix.length, 3);
    assert.equal(metrics.confusionMatrix.matrix[0].length, 3);
    assert.ok(metrics.macroF1 >= 0 && metrics.macroF1 <= 1);
    assert.ok(fs.existsSync(path.join(tmpResults, 'confusion_logreg.json')));
    assert.ok(fs.existsSync(path.join(tmpResults, 'errors_logreg.csv')));

    // Also verify exact confusion matrix math on known arrays
    const exact = computeClassificationMetrics(
      ['Positive', 'Negative', 'Neutral', 'Positive'],
      ['Positive', 'Negative', 'Positive', 'Positive'],
      config.data.classes
    );
    assert.equal(exact.accuracy, 0.75);
    assert.deepEqual(exact.confusionMatrix.matrix, [
      [2, 0, 0],
      [0, 1, 0],
      [1, 0, 0],
    ]);
  } finally {
    fs.rmSync(tmpResults, { recursive: true, force: true });
  }
});

test('TC8: prediction on sample Hinglish sentences returns a valid label', () => {
  const samplePath = resolveProjectPath('data/sample.csv');
  const { rows } = loadAndCleanDataset(samplePath, config);
  const splits = stratifiedSplit(rows, config.data.splitRatios, config.seed, config.data.classes);

  const logreg = new LogisticRegressionModel({ epochs: 120 });
  logreg.train(splits.train, splits.val);

  const queries = [
    'movie bahut acchi thi',
    'service is not good yaar',
    'kal shaam ko meeting hai',
  ];
  const preds = logreg.predict(queries);
  assert.equal(preds.length, 3);
  for (const pred of preds) {
    assert.ok(VALID_CLASSES.has(pred.label));
    assert.ok(typeof pred.confidence === 'number');
  }
});
