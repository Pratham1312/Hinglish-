import { loadConfig } from '../config.js';
import { loadSplits } from '../data.js';
import { LogisticRegressionModel } from '../models/logreg.js';
import { LinearSvmModel } from '../models/svm.js';
import { LstmModel } from '../models/lstm.js';

function parseArgs(argv) {
  return {
    withLstm: argv.includes('--with-lstm'),
    normalize: !argv.includes('--no-normalize'),
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const config = loadConfig();
  const { train, val, metadata } = loadSplits(config.data.splitsDir, config);

  console.log(`=== Model Training ===`);
  console.log(
    `Dataset source: ${metadata.sourceFile || 'data/splits'} | train=${train.length}, val=${val.length} | normalize=${args.normalize}`
  );

  // 1. Multinomial Logistic Regression
  const logreg = new LogisticRegressionModel({ normalize: args.normalize });
  const logregSummary = logreg.train(train, val);
  const logregPath = logreg.save(config.models.dir);
  console.log(
    `[logreg] vocab=${logregSummary.vocabSize}, trainLoss=${logregSummary.trainLoss}, valAcc=${logregSummary.valAccuracy} -> saved to ${logregPath}`
  );

  // 2. Linear SVM (One-vs-Rest)
  const svm = new LinearSvmModel({ normalize: args.normalize });
  const svmSummary = svm.train(train, val);
  const svmPath = svm.save(config.models.dir);
  console.log(
    `[svm]    vocab=${svmSummary.vocabSize}, hingeLoss=${svmSummary.trainLoss}, valAcc=${svmSummary.valAccuracy} -> saved to ${svmPath}`
  );

  // 3. Optional LSTM
  if (args.withLstm) {
    console.log(`[lstm]   training TensorFlow.js Embedding -> LSTM -> Dense model...`);
    const lstm = new LstmModel({ normalize: args.normalize });
    const lstmSummary = await lstm.train(train, val);
    const lstmDir = await lstm.save(config.models.dir);
    console.log(
      `[lstm]   vocab=${lstmSummary.vocabSize}, epochs=${lstmSummary.epochsRan}, trainLoss=${lstmSummary.trainLoss}, valAcc=${lstmSummary.valAccuracy} -> saved to ${lstmDir}`
    );
  } else {
    console.log(`[lstm]   skipped (pass \`-- --with-lstm\` to train the optional LSTM model).`);
  }

  console.log(`\nTraining complete. Run \`npm run evaluate\` to evaluate on the held-out test split.`);
}

main().catch((err) => {
  console.error('Training failed:', err);
  process.exit(1);
});
