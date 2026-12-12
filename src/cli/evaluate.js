import { loadConfig } from '../config.js';
import { loadSplits } from '../data.js';
import { LogisticRegressionModel } from '../models/logreg.js';
import { LinearSvmModel } from '../models/svm.js';
import { LstmModel } from '../models/lstm.js';
import { TransformerModel, isTransformerCached } from '../models/transformer.js';
import {
  evaluateModel,
  printComparisonTable,
  saveComparisonResults,
} from '../evaluate.js';

function parseArgs(argv) {
  return {
    normalize: !argv.includes('--no-normalize'),
    skipTransformer: argv.includes('--skip-transformer'),
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const config = loadConfig();
  const { train, val, test } = loadSplits(config.data.splitsDir, config);

  console.log(`=== Model Evaluation ===`);
  console.log(`Test split size: ${test.length} samples | normalize=${args.normalize}`);

  const results = [];

  // 1. Logistic Regression
  const logreg = LogisticRegressionModel.load(config.models.dir);
  if (logreg) {
    if (logreg.normalize !== args.normalize) {
      console.warn(
        `Warning: logreg was trained with normalize=${logreg.normalize}, evaluating with normalize=${args.normalize}.`
      );
    }
    const res = await evaluateModel('logreg', logreg, test, {
      resultsDir: config.resultsDir,
      normalize: args.normalize,
      classes: config.data.classes,
    });
    results.push(res);
  } else {
    console.warn(`Skipping logreg: no saved model found in ${config.models.dir}/.`);
  }

  // 2. Linear SVM
  const svm = LinearSvmModel.load(config.models.dir);
  if (svm) {
    if (svm.normalize !== args.normalize) {
      console.warn(
        `Warning: svm was trained with normalize=${svm.normalize}, evaluating with normalize=${args.normalize}.`
      );
    }
    const res = await evaluateModel('svm', svm, test, {
      resultsDir: config.resultsDir,
      normalize: args.normalize,
      classes: config.data.classes,
    });
    results.push(res);
  } else {
    console.warn(`Skipping svm: no saved model found in ${config.models.dir}/.`);
  }

  // 3. Optional LSTM (if trained & saved)
  const lstm = await LstmModel.load(config.models.dir);
  if (lstm) {
    const res = await evaluateModel('lstm', lstm, test, {
      resultsDir: config.resultsDir,
      normalize: args.normalize,
      classes: config.data.classes,
    });
    results.push(res);
  }

  // 4. Pretrained Transformer (XLM-R)
  if (!args.skipTransformer) {
    const transformer = new TransformerModel({ normalize: args.normalize });
    const cached = isTransformerCached(transformer.modelId, transformer.cacheDir);
    console.log(
      `\n[transformer] Loading ${transformer.modelId} (${cached ? 'from local cache' : 'downloading to local cache'})...`
    );
    try {
      const res = await evaluateModel('transformer', transformer, test, {
        resultsDir: config.resultsDir,
        normalize: args.normalize,
        classes: config.data.classes,
        onProgress: (done, total) => {
          console.log(`[transformer] Inference progress: ${done}/${total}`);
        },
      });
      results.push(res);
    } catch (err) {
      console.warn(
        `[transformer] Skipping pretrained transformer evaluation (${err.message}).`
      );
    }
  }

  if (results.length === 0) {
    console.error('No models were evaluated. Run `npm run train` first.');
    process.exit(1);
  }

  saveComparisonResults(results, {
    resultsDir: config.resultsDir,
    config,
    splitSizes: { train: train.length, val: val.length, test: test.length },
    normalize: args.normalize,
  });

  printComparisonTable(results);

  console.log('\nPer-Class F1 Breakdown:');
  for (const m of results) {
    const p = m.perClass;
    console.log(
      `  ${m.model.padEnd(12)} -> Positive: ${p.Positive.f1.toFixed(4)} | Negative: ${p.Negative.f1.toFixed(4)} | Neutral: ${p.Neutral.f1.toFixed(4)}`
    );
  }

  console.log(`\nSaved metrics, comparison CSV, confusion matrices, and error logs to ${config.resultsDir}/`);
}

main().catch((err) => {
  console.error('Evaluation failed:', err);
  process.exit(1);
});
