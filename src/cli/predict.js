import { loadConfig } from '../config.js';
import { preprocessText } from '../preprocess.js';
import { LogisticRegressionModel } from '../models/logreg.js';
import { LinearSvmModel } from '../models/svm.js';
import { LstmModel } from '../models/lstm.js';
import { TransformerModel, isTransformerCached } from '../models/transformer.js';

async function main() {
  const rawArgs = process.argv.slice(2);
  const normalize = !rawArgs.includes('--no-normalize');
  const includeTransformer = rawArgs.includes('--with-transformer');
  const textParts = rawArgs.filter((a) => a !== '--no-normalize' && a !== '--with-transformer');
  const text = textParts.join(' ').trim();

  if (!text) {
    console.error('Usage: npm run predict -- "movie bahut acchi thi"');
    process.exit(1);
  }

  const config = loadConfig();
  const cleaned = preprocessText(text, { normalize });

  console.log(`Input   : ${text}`);
  console.log(`Cleaned : ${cleaned}`);
  console.log('\nPredictions:');

  const predictions = [];

  const logreg = LogisticRegressionModel.load(config.models.dir);
  if (logreg) {
    const [pred] = logreg.predict([text], { normalize });
    predictions.push({ model: 'logreg', ...pred });
  }

  const svm = LinearSvmModel.load(config.models.dir);
  if (svm) {
    const [pred] = svm.predict([text], { normalize });
    predictions.push({ model: 'svm', ...pred });
  }

  const lstm = await LstmModel.load(config.models.dir);
  if (lstm) {
    const [pred] = await lstm.predict([text], { normalize });
    predictions.push({ model: 'lstm', ...pred });
  }

  const transformer = new TransformerModel({ normalize });
  if (includeTransformer || isTransformerCached(transformer.modelId, transformer.cacheDir)) {
    try {
      const [pred] = await transformer.predict([text], { normalize });
      predictions.push({ model: 'transformer', ...pred });
    } catch (err) {
      console.warn(`  transformer : unavailable (${err.message})`);
    }
  }

  if (predictions.length === 0) {
    console.error('No trained models found. Run `npm run prepare && npm run train` first.');
    process.exit(1);
  }

  for (const p of predictions) {
    console.log(
      `  ${p.model.padEnd(12)} -> ${p.label.padEnd(8)} (confidence: ${(p.confidence * 100).toFixed(1)}%)`
    );
  }
}

main().catch((err) => {
  console.error('Prediction failed:', err);
  process.exit(1);
});
