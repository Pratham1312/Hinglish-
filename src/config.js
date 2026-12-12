import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PROJECT_ROOT = path.resolve(__dirname, '..');

/**
 * Loads `config/default.json`. Optionally merges an override object.
 */
export function loadConfig(configPath = path.join(PROJECT_ROOT, 'config', 'default.json')) {
  const raw = fs.readFileSync(configPath, 'utf8');
  return JSON.parse(raw);
}

/**
 * Loads the Hinglish spelling normalization dictionary from `config/normalization.json`.
 */
export function loadNormalizationDict(
  dictPath = path.join(PROJECT_ROOT, 'config', 'normalization.json')
) {
  if (!fs.existsSync(dictPath)) {
    return {};
  }
  return JSON.parse(fs.readFileSync(dictPath, 'utf8'));
}

export function resolveProjectPath(relOrAbs) {
  if (path.isAbsolute(relOrAbs)) return relOrAbs;
  return path.resolve(PROJECT_ROOT, relOrAbs);
}
