import { loadConfig, loadNormalizationDict } from './config.js';

const DEFAULT_CONFIG = loadConfig();
const DEFAULT_NORM_DICT = loadNormalizationDict();

// Matches URLs such as https://t.co/abc or www.example.com
const URL_REGEX = /(?:https?:\/\/|www\.)\S+/gi;
// Matches social media @mentions
const MENTION_REGEX = /@[a-z0-9_]+/gi;
// Matches hashtags while capturing the tag word
const HASHTAG_REGEX = /#([a-z0-9_]+)/gi;
// Matches emoji sequences (including skin tones, variation selectors, and ZWJ sequences)
const EMOJI_REGEX = /\p{Extended_Pictographic}(?:\uFE0F|\u200D\p{Extended_Pictographic})*/gu;
// Punctuation to remove without touching <url>, <user>, or emojis
const PUNCT_REGEX = /[.,!?;:"'()[\]{}|/\\~*+=^`\-_@#$%&]+/g;

/**
 * Collapses runs of > maxRepeats identical ASCII letters (e.g. "soooo" -> "soo").
 */
export function normalizeRepeatedChars(token, maxRepeats = 2) {
  if (!token || token.startsWith('<') && token.endsWith('>')) {
    return token;
  }
  const regex = new RegExp(`([a-z])\\1{${maxRepeats},}`, 'gi');
  return token.replace(regex, (_, ch) => ch.repeat(maxRepeats));
}

/**
 * Preprocesses a Hinglish social media string.
 *
 * - Lowercases text
 * - Replaces URLs with `<url>` and @mentions with `<user>`
 * - Strips `#` from hashtags while keeping the tag word
 * - Preserves emojis as standalone tokens
 * - Preserves negation words (nahi, na, mat, not, no, never, nahin)
 * - Does NOT remove stop words or stem
 * - When `options.normalize` is true (default), collapses repeated characters
 *   and applies `config/normalization.json` Hinglish spelling normalization.
 */
export function preprocessText(text, options = {}) {
  if (text === null || text === undefined) return '';
  const normalize = options.normalize ?? DEFAULT_CONFIG.preprocessing.normalize ?? true;
  const maxRepeatedChars =
    options.maxRepeatedChars ?? DEFAULT_CONFIG.preprocessing.maxRepeatedChars ?? 2;
  const normDict = options.normDict ?? DEFAULT_NORM_DICT;

  let s = String(text);

  // Lowercase first so URL/mention/hashtag patterns work uniformly
  s = s.toLowerCase();

  // Replace URLs and mentions with special placeholder tokens
  s = s.replace(URL_REGEX, ' <url> ');
  s = s.replace(MENTION_REGEX, ' <user> ');

  // Keep hashtag text, drop '#'
  s = s.replace(HASHTAG_REGEX, ' $1 ');

  // Pad emojis with spaces so adjacent emojis or word+emoji become separate tokens
  s = s.replace(EMOJI_REGEX, (match) => ` ${match} `);

  // Strip punctuation while preserving <url>, <user>, and emojis
  s = s.replace(PUNCT_REGEX, ' ');

  // Tokenize by whitespace
  const rawTokens = s.trim().split(/\s+/).filter(Boolean);

  if (!normalize) {
    return rawTokens.join(' ');
  }

  const normalizedTokens = rawTokens.map((tok) => {
    if (tok === '<url>' || tok === '<user>') {
      return tok;
    }
    const collapsed = normalizeRepeatedChars(tok, maxRepeatedChars);
    return normDict[collapsed] ?? normDict[tok] ?? collapsed;
  });

  return normalizedTokens.join(' ');
}

/**
 * Returns preprocessed whitespace-separated tokens.
 */
export function tokenize(text, options = {}) {
  const cleaned = preprocessText(text, options);
  if (!cleaned) return [];
  return cleaned.split(/\s+/).filter(Boolean);
}
