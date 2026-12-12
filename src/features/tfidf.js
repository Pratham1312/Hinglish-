import { tokenize } from '../preprocess.js';

/**
 * Pure-JS TF-IDF Vectorizer supporting configurable n-gram ranges, minDf,
 * maxFeatures, and sublinear TF scaling.
 *
 * Fit strictly on the training split to prevent data leakage.
 */
export class TfidfVectorizer {
  constructor(options = {}) {
    this.ngramRange = options.ngramRange || [1, 2];
    this.minDf = options.minDf ?? 1;
    this.maxFeatures = options.maxFeatures ?? 15000;
    this.sublinearTf = options.sublinearTf ?? true;
    this.normalizePreprocess = options.normalize ?? true;

    this.vocab = new Map(); // term -> featureIndex
    this.idf = [];          // featureIndex -> idf weight
    this.numFeatures = 0;
  }

  /**
   * Extracts n-grams from an array of unigram tokens.
   */
  extractNgrams(tokens) {
    const [minN, maxN] = this.ngramRange;
    const ngrams = [];
    for (let n = minN; n <= maxN; n += 1) {
      for (let i = 0; i <= tokens.length - n; i += 1) {
        ngrams.push(n === 1 ? tokens[i] : tokens.slice(i, i + n).join(' '));
      }
    }
    return ngrams;
  }

  /**
   * Fits vocabulary and IDF weights on training texts only.
   */
  fit(texts) {
    const numDocs = texts.length;
    const dfCounts = new Map();

    for (const text of texts) {
      const tokens = tokenize(text, { normalize: this.normalizePreprocess });
      const ngrams = this.extractNgrams(tokens);
      const uniqueTerms = new Set(ngrams);
      for (const term of uniqueTerms) {
        dfCounts.set(term, (dfCounts.get(term) || 0) + 1);
      }
    }

    // Filter by minDf, sort by descending DF (then lexicographically for determinism)
    const eligible = [];
    for (const [term, df] of dfCounts.entries()) {
      if (df >= this.minDf) {
        eligible.push({ term, df });
      }
    }

    // Fallback: if strict minDf yields empty vocab on tiny datasets, keep all terms
    const finalTerms =
      eligible.length > 0
        ? eligible
        : Array.from(dfCounts.entries()).map(([term, df]) => ({ term, df }));

    finalTerms.sort((a, b) => b.df - a.df || a.term.localeCompare(b.term));
    const capped =
      this.maxFeatures && finalTerms.length > this.maxFeatures
        ? finalTerms.slice(0, this.maxFeatures)
        : finalTerms;

    this.vocab = new Map();
    this.idf = new Array(capped.length);

    for (let i = 0; i < capped.length; i += 1) {
      const { term, df } = capped[i];
      this.vocab.set(term, i);
      // Smooth IDF matching scikit-learn default: log((1 + N) / (1 + df)) + 1
      this.idf[i] = Math.log((1 + numDocs) / (1 + df)) + 1;
    }

    this.numFeatures = capped.length;
    return this;
  }

  /**
   * Transforms a single text into an L2-normalized sparse vector:
   * Array<[featureIndex, tfidfValue]>.
   */
  transformOne(text, preprocessOptions = null) {
    const normFlag =
      preprocessOptions && preprocessOptions.normalize !== undefined
        ? preprocessOptions.normalize
        : this.normalizePreprocess;

    const tokens = tokenize(text, { normalize: normFlag });
    const ngrams = this.extractNgrams(tokens);

    const tfMap = new Map();
    for (const term of ngrams) {
      const idx = this.vocab.get(term);
      if (idx !== undefined) {
        tfMap.set(idx, (tfMap.get(idx) || 0) + 1);
      }
    }

    const sparse = [];
    let normSq = 0;

    for (const [idx, count] of tfMap.entries()) {
      const tf = this.sublinearTf ? 1 + Math.log(count) : count;
      const val = tf * this.idf[idx];
      sparse.push([idx, val]);
      normSq += val * val;
    }

    if (normSq > 0) {
      const norm = Math.sqrt(normSq);
      for (let i = 0; i < sparse.length; i += 1) {
        sparse[i][1] /= norm;
      }
    }

    return sparse;
  }

  /**
   * Transforms an array of texts into sparse TF-IDF vectors.
   */
  transform(texts, preprocessOptions = null) {
    return texts.map((t) => this.transformOne(t, preprocessOptions));
  }

  fitTransform(texts) {
    this.fit(texts);
    return this.transform(texts);
  }

  toJSON() {
    return {
      ngramRange: this.ngramRange,
      minDf: this.minDf,
      maxFeatures: this.maxFeatures,
      sublinearTf: this.sublinearTf,
      normalizePreprocess: this.normalizePreprocess,
      vocabEntries: Array.from(this.vocab.entries()),
      idf: this.idf,
    };
  }

  static fromJSON(json) {
    const vec = new TfidfVectorizer({
      ngramRange: json.ngramRange,
      minDf: json.minDf,
      maxFeatures: json.maxFeatures,
      sublinearTf: json.sublinearTf,
      normalize: json.normalizePreprocess,
    });
    vec.vocab = new Map(json.vocabEntries);
    vec.idf = json.idf;
    vec.numFeatures = vec.idf.length;
    return vec;
  }
}
