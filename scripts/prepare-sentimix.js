/**
 * Converts SemEval-2020 Task 9 (SentiMix Hinglish) CoNLL-format files into
 * a standardized `text,label` CSV at `data/hinglish.csv`.
 *
 * Typical SentiMix CoNLL format:
 *   meta\t12345\tpositive
 *   kal\tHin
 *   match\tEng
 *   mast\tHin
 *   tha\tHin
 *   <blank line>
 *
 * Usage:
 *   node scripts/prepare-sentimix.js --input path/to/train_conll.txt path/to/dev_conll.txt --output data/hinglish.csv
 */

import fs from 'node:fs';
import path from 'node:path';
import { stringifyCsv } from '../src/utils/csv.js';
import { loadConfig } from '../src/config.js';

function parseArgs(argv) {
  const inputs = [];
  let output = 'data/hinglish.csv';

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--input' || arg === '-i') {
      while (i + 1 < argv.length && !argv[i + 1].startsWith('-')) {
        inputs.push(argv[++i]);
      }
    } else if (arg === '--output' || arg === '-o') {
      if (i + 1 < argv.length) {
        output = argv[++i];
      }
    } else if (!arg.startsWith('-')) {
      inputs.push(arg);
    }
  }
  return { inputs, output };
}

/**
 * Joins tokens into a readable tweet string without inserting spaces before
 * common closing punctuation.
 */
function joinTokens(tokens) {
  let out = '';
  for (const tok of tokens) {
    if (!tok) continue;
    if (out === '') {
      out = tok;
    } else if (/^[.,!?;:%)\]]+$/.test(tok)) {
      out += tok;
    } else if (out.endsWith('@') || out.endsWith('#') || out.endsWith('(') || out.endsWith('[')) {
      out += tok;
    } else {
      out += ` ${tok}`;
    }
  }
  return out.trim();
}

export function parseSentiMixConll(content, labelMapping) {
  const rows = [];
  const lines = content.split(/\r?\n/);

  let currentLabel = null;
  let currentTokens = [];
  let skippedNoLabel = 0;

  const flush = () => {
    if (currentTokens.length > 0) {
      if (currentLabel) {
        rows.push({
          text: joinTokens(currentTokens),
          label: currentLabel.toLowerCase(),
        });
      } else {
        skippedNoLabel += 1;
      }
    }
    currentLabel = null;
    currentTokens = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flush();
      continue;
    }

    // Meta line: "meta\t<uid>\t<sentiment>" or "meta <uid> <sentiment>"
    const parts = line.split(/\t+|\s{2,}/);
    if (parts[0].toLowerCase() === 'meta' || line.startsWith('meta\t') || line.startsWith('meta ')) {
      if (currentTokens.length > 0) {
        flush();
      }
      const metaParts = line.split(/\s+/);
      const rawLabel = (metaParts[2] || '').trim().toLowerCase();
      if (rawLabel && labelMapping[rawLabel]) {
        currentLabel = labelMapping[rawLabel];
      } else if (rawLabel === 'positive' || rawLabel === 'negative' || rawLabel === 'neutral') {
        currentLabel = rawLabel;
      } else {
        currentLabel = null;
      }
      continue;
    }

    // Token line: "<token>\t<lang_tag>"
    const tabIdx = rawLine.indexOf('\t');
    const token = (tabIdx >= 0 ? rawLine.slice(0, tabIdx) : line.split(/\s+/)[0]).trim();
    if (token) {
      currentTokens.push(token);
    }
  }

  flush();
  return { rows, skippedNoLabel };
}

function main() {
  const { inputs, output } = parseArgs(process.argv.slice(2));
  if (inputs.length === 0) {
    console.error('Usage: node scripts/prepare-sentimix.js --input <conll_file1> [conll_file2 ...] [--output data/hinglish.csv]');
    process.exit(1);
  }

  const config = loadConfig();
  const labelMapping = config.data.labelMapping;

  const allRows = [];
  let totalSkipped = 0;

  for (const inputPath of inputs) {
    const absPath = path.resolve(inputPath);
    if (!fs.existsSync(absPath)) {
      console.error(`Input file not found: ${absPath}`);
      process.exit(1);
    }
    const content = fs.readFileSync(absPath, 'utf8');
    const { rows, skippedNoLabel } = parseSentiMixConll(content, labelMapping);
    console.log(`Parsed ${rows.length} tweets from ${inputPath} (skipped ${skippedNoLabel} without gold labels).`);
    allRows.push(...rows);
    totalSkipped += skippedNoLabel;
  }

  const outPath = path.resolve(output);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const csvText = stringifyCsv(['text', 'label'], allRows.map((r) => [r.text, r.label]));
  fs.writeFileSync(outPath, csvText, 'utf8');

  console.log(`\nSaved ${allRows.length} rows to ${output} (total skipped without label: ${totalSkipped}).`);
  console.log('Next step: run `npm run prepare` to inspect, clean, and split the dataset.');
}

// Run CLI only when executed directly
if (
  process.argv[1] &&
  (import.meta.url === `file://${path.resolve(process.argv[1]).replace(/\\/g, '/')}` ||
    process.argv[1].endsWith('prepare-sentimix.js'))
) {
  main();
}
