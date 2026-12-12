import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, resolveProjectPath } from './config.js';
import { parseCsvRecords, stringifyCsv } from './utils/csv.js';
import { createRng, shuffled } from './utils/random.js';

/**
 * Resolves the dataset file path: uses primary (`data/hinglish.csv`) if present,
 * otherwise falls back to `data/sample.csv`.
 */
export function resolveDatasetPath(customPath, config = loadConfig()) {
  if (customPath) {
    const abs = resolveProjectPath(customPath);
    if (!fs.existsSync(abs)) {
      throw new Error(`Dataset file not found: ${abs}`);
    }
    return abs;
  }
  const primary = resolveProjectPath(config.data.primaryPath);
  if (fs.existsSync(primary)) {
    return primary;
  }
  const fallback = resolveProjectPath(config.data.fallbackPath);
  if (fs.existsSync(fallback)) {
    return fallback;
  }
  throw new Error(
    `Neither ${config.data.primaryPath} nor ${config.data.fallbackPath} exists.`
  );
}

/**
 * Maps a raw label string (case-insensitive) to canonical Positive/Negative/Neutral
 * using config.data.labelMapping, or returns null if invalid.
 */
export function mapLabel(rawLabel, config = loadConfig()) {
  if (rawLabel === null || rawLabel === undefined) return null;
  const key = String(rawLabel).trim().toLowerCase();
  if (!key) return null;
  const mapped = config.data.labelMapping[key];
  if (mapped && config.data.classes.includes(mapped)) {
    return mapped;
  }
  // Direct case-insensitive match against canonical classes
  const direct = config.data.classes.find((c) => c.toLowerCase() === key);
  return direct || null;
}

/**
 * Loads, inspects, and cleans a CSV dataset containing `text` and `label` columns.
 * Returns { rows, stats } where `rows` are `{ text, label }` with invalid and
 * duplicate entries removed.
 */
export function loadAndCleanDataset(filePath, config = loadConfig()) {
  const rawContent = fs.readFileSync(filePath, 'utf8');
  const records = parseCsvRecords(rawContent);

  if (records.length === 0) {
    return {
      rows: [],
      hasTextField: false,
      hasLabelField: false,
      stats: {
        totalRaw: 0,
        missingText: 0,
        missingLabel: 0,
        invalidLabel: 0,
        duplicates: 0,
        validCount: 0,
        classDistribution: Object.fromEntries(config.data.classes.map((c) => [c, 0])),
      },
    };
  }

  const firstKeys = Object.keys(records[0]);
  const hasTextField = firstKeys.includes('text');
  const hasLabelField = firstKeys.includes('label');

  if (!hasTextField || !hasLabelField) {
    throw new Error(
      `CSV must contain 'text' and 'label' columns. Found columns: ${firstKeys.join(', ')}`
    );
  }

  let missingText = 0;
  let missingLabel = 0;
  let invalidLabel = 0;
  let duplicates = 0;

  const seenTexts = new Set();
  const cleaned = [];
  const classCounts = Object.fromEntries(config.data.classes.map((c) => [c, 0]));

  for (const rec of records) {
    const rawText = rec.text === undefined || rec.text === null ? '' : String(rec.text).trim();
    const rawLabel = rec.label === undefined || rec.label === null ? '' : String(rec.label).trim();

    if (!rawText) {
      missingText += 1;
      continue;
    }
    if (!rawLabel) {
      missingLabel += 1;
      continue;
    }

    const canonicalLabel = mapLabel(rawLabel, config);
    if (!canonicalLabel) {
      invalidLabel += 1;
      continue;
    }

    // Deduplicate on trimmed text to prevent train/val/test leakage
    const dedupKey = rawText.toLowerCase();
    if (seenTexts.has(dedupKey)) {
      duplicates += 1;
      continue;
    }
    seenTexts.add(dedupKey);

    cleaned.push({ text: rawText, label: canonicalLabel });
    classCounts[canonicalLabel] += 1;
  }

  return {
    rows: cleaned,
    hasTextField,
    hasLabelField,
    stats: {
      totalRaw: records.length,
      missingText,
      missingLabel,
      invalidLabel,
      duplicates,
      validCount: cleaned.length,
      classDistribution: classCounts,
    },
  };
}

/**
 * Performs a deterministic stratified train/val/test split (default 70/15/15).
 */
export function stratifiedSplit(
  rows,
  ratios = { train: 0.7, val: 0.15, test: 0.15 },
  seed = 42,
  classes = ['Positive', 'Negative', 'Neutral']
) {
  const rng = createRng(seed);
  const byClass = new Map(classes.map((c) => [c, []]));

  for (const row of rows) {
    if (!byClass.has(row.label)) {
      byClass.set(row.label, []);
    }
    byClass.get(row.label).push(row);
  }

  const train = [];
  const val = [];
  const test = [];

  for (const [, classRows] of byClass.entries()) {
    const shuffledRows = shuffled(classRows, rng);
    const n = shuffledRows.length;
    if (n === 0) continue;

    let nTrain = Math.round(n * ratios.train);
    let nVal = Math.round(n * ratios.val);
    let nTest = n - nTrain - nVal;

    // Guarantee at least 1 sample in val and test when class size >= 3
    if (n >= 3) {
      if (nVal === 0) {
        nVal = 1;
        nTrain = Math.max(1, nTrain - 1);
      }
      if (nTest <= 0) {
        nTest = 1;
        nTrain = Math.max(1, nTrain - 1);
      }
      nTest = n - nTrain - nVal;
    }

    train.push(...shuffledRows.slice(0, nTrain));
    val.push(...shuffledRows.slice(nTrain, nTrain + nVal));
    test.push(...shuffledRows.slice(nTrain + nVal));
  }

  return {
    train: shuffled(train, rng),
    val: shuffled(val, rng),
    test: shuffled(test, rng),
  };
}

/**
 * Saves train, val, and test splits plus metadata.json to `splitsDir`.
 */
export function saveSplits(splits, splitsDir, metadata = {}) {
  const absDir = resolveProjectPath(splitsDir);
  fs.mkdirSync(absDir, { recursive: true });

  for (const name of ['train', 'val', 'test']) {
    const csv = stringifyCsv(
      ['text', 'label'],
      splits[name].map((r) => [r.text, r.label])
    );
    fs.writeFileSync(path.join(absDir, `${name}.csv`), csv, 'utf8');
  }

  fs.writeFileSync(
    path.join(absDir, 'metadata.json'),
    JSON.stringify(metadata, null, 2),
    'utf8'
  );
}

/**
 * Loads existing splits from `data/splits/`.
 */
export function loadSplits(splitsDir = 'data/splits', config = loadConfig()) {
  const absDir = resolveProjectPath(splitsDir);
  const result = {};

  for (const name of ['train', 'val', 'test']) {
    const filePath = path.join(absDir, `${name}.csv`);
    if (!fs.existsSync(filePath)) {
      throw new Error(
        `Missing split file ${filePath}. Run \`npm run prepare\` first.`
      );
    }
    const records = parseCsvRecords(fs.readFileSync(filePath, 'utf8'));
    result[name] = records.map((r) => ({
      text: String(r.text ?? ''),
      label: mapLabel(r.label, config) || String(r.label ?? ''),
    }));
  }

  const metaPath = path.join(absDir, 'metadata.json');
  result.metadata = fs.existsSync(metaPath)
    ? JSON.parse(fs.readFileSync(metaPath, 'utf8'))
    : {};

  return result;
}
