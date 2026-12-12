import path from 'node:path';
import { loadConfig, PROJECT_ROOT } from '../config.js';
import {
  loadAndCleanDataset,
  resolveDatasetPath,
  saveSplits,
  stratifiedSplit,
} from '../data.js';

function parseArgs(argv) {
  let input = null;
  for (let i = 0; i < argv.length; i += 1) {
    if ((argv[i] === '--input' || argv[i] === '-i') && argv[i + 1]) {
      input = argv[++i];
    }
  }
  return { input };
}

function countByClass(rows, classes) {
  const counts = Object.fromEntries(classes.map((c) => [c, 0]));
  for (const r of rows) {
    counts[r.label] = (counts[r.label] || 0) + 1;
  }
  return counts;
}

function main() {
  const config = loadConfig();
  const { input } = parseArgs(process.argv.slice(2));
  const datasetPath = resolveDatasetPath(input, config);
  const relPath = path.relative(PROJECT_ROOT, datasetPath);

  console.log(`=== Dataset Preparation ===`);
  console.log(`Source file : ${relPath}`);

  const { rows, stats } = loadAndCleanDataset(datasetPath, config);

  console.log(`\nInspection Report:`);
  console.log(`  Raw rows        : ${stats.totalRaw}`);
  console.log(`  Missing text    : ${stats.missingText}`);
  console.log(`  Missing label   : ${stats.missingLabel}`);
  console.log(`  Invalid labels  : ${stats.invalidLabel}`);
  console.log(`  Duplicates      : ${stats.duplicates}`);
  console.log(`  Valid rows kept : ${stats.validCount}`);
  console.log(`  Class distribution:`);
  for (const cls of config.data.classes) {
    const cnt = stats.classDistribution[cls] || 0;
    const pct = stats.validCount > 0 ? ((cnt / stats.validCount) * 100).toFixed(1) : '0.0';
    console.log(`    ${cls.padEnd(10)} : ${cnt} (${pct}%)`);
  }

  const splits = stratifiedSplit(
    rows,
    config.data.splitRatios,
    config.seed,
    config.data.classes
  );

  const metadata = {
    sourceFile: relPath.replace(/\\/g, '/'),
    seed: config.seed,
    splitRatios: config.data.splitRatios,
    stats,
    splitSizes: {
      train: splits.train.length,
      val: splits.val.length,
      test: splits.test.length,
    },
    splitClassDistributions: {
      train: countByClass(splits.train, config.data.classes),
      val: countByClass(splits.val, config.data.classes),
      test: countByClass(splits.test, config.data.classes),
    },
    preparedAt: new Date().toISOString(),
  };

  saveSplits(splits, config.data.splitsDir, metadata);

  console.log(`\nStratified Split (seed=${config.seed}, 70/15/15) saved to ${config.data.splitsDir}/:`);
  console.log(`  train.csv : ${splits.train.length} rows`);
  console.log(`  val.csv   : ${splits.val.length} rows`);
  console.log(`  test.csv  : ${splits.test.length} rows`);
}

main();
