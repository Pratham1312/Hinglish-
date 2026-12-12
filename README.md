# hinglish-sentiment-node

Academic proof-of-concept for **Hinglish (Hindi-English code-mixed, Roman-script) sentiment analysis** into three classes (**Positive**, **Negative**, **Neutral**) in pure Node.js (ES modules, Node 20+).

Built for an MCA research project: *"Multilingual Sentiment Analysis for Indian Social Media Text Using Transformer-Based Models"*, enabling a controlled, reproducible comparison on the identical dataset split and evaluation metrics across:
1. **TF-IDF + Multinomial Logistic Regression** (pure JS)
2. **TF-IDF + Linear SVM** (One-vs-Rest, Hinge Loss, SGD in pure JS)
3. **Optional LSTM** (`@tensorflow/tfjs`: `Embedding -> LSTM -> Dense(softmax)`, enabled via `--with-lstm`)
4. **Pretrained Multilingual Transformer** (`@huggingface/transformers`: `onnx-community/twitter-xlm-roberta-base-sentiment-ONNX`, ONNX conversion of `cardiffnlp/twitter-xlm-roberta-base-sentiment`, inference-only)

---

## Architecture Pipeline

```mermaid
flowchart LR
  A["Dataset CSV (text, label)"] --> B["Inspect, Clean & Stratified Split (70/15/15, seed=42)"]
  B --> C["Preprocess (URL/Mention, Emoji tokens, Hinglish norm, Negation kept)"]
  C --> D["Features (TF-IDF 1-2 n-grams / Tokenizer)"]
  D --> E["Models (LogReg, SVM, optional LSTM, Pretrained XLM-R)"]
  E --> F["Predict (CLI & Express Web Demo)"]
  E --> G["Evaluate (Accuracy, Macro-F1, Weighted-F1, 3x3 Confusion Matrix)"]
  G --> H["Compare (metrics.json, comparison.csv, errors_*.csv)"]
```

---

## Folder Structure

```text
hinglish-sentiment-node/
├── config/
│   ├── default.json          # Seed, split ratios, n-grams, model hyperparams
│   └── normalization.json    # Editable Hinglish spelling normalization map
├── data/
│   ├── sample.csv            # 60 hand-written Hinglish examples (runs out of the box)
│   └── splits/               # Generated train.csv, val.csv, test.csv, metadata.json
├── models/                   # Saved trained models (logreg.json, svm.json, lstm/)
├── public/
│   └── index.html            # Single-page Express web demo UI
├── results/                  # Evaluation metrics, comparison CSV, confusion matrices, error logs
├── scripts/
│   └── prepare-sentimix.js   # Converts SentiMix 2020 CoNLL files -> data/hinglish.csv
├── src/
│   ├── cli/
│   │   ├── prepare.js
│   │   ├── train.js
│   │   ├── evaluate.js
│   │   └── predict.js
│   ├── features/
│   │   └── tfidf.js
│   ├── models/
│   │   ├── logreg.js
│   │   ├── svm.js
│   │   ├── lstm.js
│   │   └── transformer.js
│   ├── utils/
│   │   ├── csv.js
│   │   └── random.js
│   ├── config.js
│   ├── data.js
│   ├── evaluate.js
│   ├── preprocess.js
│   └── server.js
└── test/
    └── pipeline.test.js      # node --test suite (TC1-TC8)
```

---

## Setup

1. Ensure **Node.js 20+** is installed.
2. Install dependencies:
   ```bash
   npm install
   ```

---

## Obtaining & Preparing the SentiMix 2020 Dataset

Out of the box, the project runs on `data/sample.csv` (60 balanced Hinglish examples). For full benchmark experiments, use **SentiMix 2020 Hinglish (SemEval-2020 Task 9)**:

1. Download the SentiMix Hinglish CoNLL dataset files (Patwa et al., SemEval-2020 Task 9) from the official SemEval-2020 Task 9 repository or CodaLab/Hugging Face mirror (typically `train_conll.txt` and `dev_conll.txt` / labeled test CoNLL files).
2. Convert the CoNLL token files into `data/hinglish.csv`:
   ```bash
   npm run prepare:sentimix -- --input path/to/train_conll.txt path/to/dev_conll.txt --output data/hinglish.csv
   ```
3. Inspect, deduplicate, and create the stratified 70/15/15 split:
   ```bash
   npm run prepare
   ```
4. For large SentiMix runs, consider setting `features.minDf` in `config/default.json` to `2` or `3` (default `1` works cleanly for both `sample.csv` and larger sets).

---

## Running Each Command

1. **Inspect, clean & split data** (`data/hinglish.csv` if present, otherwise `data/sample.csv`):
   ```bash
   npm run prepare
   ```

2. **Train baseline models** (LogReg + Linear SVM):
   ```bash
   npm run train
   ```
   Include the optional TensorFlow.js LSTM:
   ```bash
   npm run train -- --with-lstm
   ```

3. **Evaluate all available models** on the shared held-out test split:
   ```bash
   npm run evaluate
   ```
   Ablation study without Hinglish spelling/repetition normalization:
   ```bash
   npm run train -- --no-normalize
   npm run evaluate -- --no-normalize
   ```
   Skip transformer inference (baselines only / offline mode):
   ```bash
   npm run evaluate -- --skip-transformer
   ```

4. **Predict on a single sentence**:
   ```bash
   npm run predict -- "movie bahut acchi thi"
   ```

5. **Run the Web Demo** (http://localhost:3000):
   ```bash
   npm start
   ```

6. **Run Tests** (`node --test`):
   ```bash
   npm test
   ```
   Include optional LSTM training test (TC5):
   ```bash
   TEST_LSTM=1 npm test
   ```

---

## Limitations

- **Pretrained-only Transformer (No Fine-Tuning):** `@huggingface/transformers` runs inference using `onnx-community/twitter-xlm-roberta-base-sentiment-ONNX` (an ONNX conversion of `cardiffnlp/twitter-xlm-roberta-base-sentiment`) out of the box without fine-tuning on Hinglish SentiMix data. Its label set (`positive`, `neutral`, `negative`) is mapped directly to `Positive`, `Neutral`, `Negative`, and zero-shot performance on Romanized Hindi idioms may lag behind fine-tuned models.
- **Sarcasm & Implicit Sentiment:** Bag-of-words n-grams and off-the-shelf sentiment classifiers struggle with Hinglish sarcasm, irony, and context-dependent slang.
- **Extreme Spelling Variation:** Romanized Hindi has no standardized orthography (e.g., *bahut/bohot/bhut/bht*). A compact static dictionary (`config/normalization.json`) only covers common variants.
- **Dataset & Domain Dependence:** Metrics measured on the 60-row `sample.csv` are only a smoke test; statistical comparisons require the full SentiMix 2020 dataset, and results depend on domain/platform distribution rather than representing universal accuracy.
