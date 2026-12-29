# Hallucination Detection (RoBERTa + NLI + Wikipedia)

Pipeline that flags likely false statements, built in stages: data preparation → RoBERTa
detector → NLI verification → evidence retrieval → FLAN-T5 correction (experimental).

**Headline result (held-out split, 33,703 examples):** detector accuracy **88.45%**, macro F1
**0.8714**, ROC-AUC **0.9454**. It does **not** yet generalise to TruthfulQA (see Results).

## Problem setup

- **Detection data:** FEVER, HaluEval (QA and summarisation) and a general hallucination set;
  168,513 examples (108,409 factual, 60,104 hallucinated), split 80/20
  (134,810 / 33,703), plus synthetic training examples.
- **NLI data:** SNLI (100,000 training pairs used; 9,842 validation; 9,824 test).
- **Correction data:** HaluEval wrong/correct pairs.
- **Benchmark:** TruthfulQA, not used in training.

## Architecture

```
statement
    │
    ├── rule checks (hand-written patterns for units and known errors)
    ├── RoBERTa-base detector (statement only)
    └── Wikipedia retrieval (all-MiniLM-L6-v2 + FAISS, top 5 sentences)
                 │
                 ▼
        NLI-RoBERTa: entailment / neutral / contradiction
                 │
                 ▼
score = 0.6 · detector + 0.4 · contradiction     (a rule match overrides)
                 │
                 ▼
verdict ──► if hallucinated: FLAN-T5-small suggests a correction
```

This is the flow in `predict.py`. Without evidence, the score is the detector probability alone.

## Results

### Detector (n = 33,703)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Factual | 0.89 | 0.94 | 0.91 | 21,682 |
| Hallucinated | 0.87 | 0.79 | 0.83 | 12,021 |

### NLI model (SNLI test, n = 9,824)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Entailment | 0.92 | 0.92 | 0.92 |
| Neutral | 0.88 | 0.88 | 0.88 |
| Contradiction | 0.93 | 0.94 | 0.94 |

### TruthfulQA (200 sampled questions)

| Measure | Value |
|---|---|
| Both true and false answer classified correctly | 11.00% |

## Key findings

1. **In-distribution scores are strong:** both classifiers do well on their held-out data.
2. **They do not transfer to TruthfulQA.** One likely factor, not yet tested: `evaluate.py`
   passes Wikipedia evidence into a detector trained on statements alone.
3. **Recall is weaker on hallucinations** (0.79) than on factual statements (0.94).
4. **The correction model does not work yet:** its saved best ROUGE-L is 0.00.

## Repository layout

```
02_preprocess_all_datasets.py  builds the training, test and benchmark CSVs
03_train_detector.py           RoBERTa detector
04_train_nli.py                NLI model
06_train_corrector.py          FLAN-T5 corrector (CPU)
retriever.py                   Wikipedia evidence retrieval
evaluate.py                    evaluation and report
predict.py                     command-line pipeline
detector_model/ nli_model/     saved results and plots
evaluation_results/            full evaluation report
```

## Reproduce

Datasets and model weights are not included. Set the data folder in the preprocessing script.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt scikit-learn
python 02_preprocess_all_datasets.py
python 03_train_detector.py
python 04_train_nli.py
python 06_train_corrector.py
python evaluate.py
python predict.py "Water boils at 50 degrees Celsius."
```

Developed on Linux with an RTX 3050 Mobile (4 GB).

## Limitations & future work

- The detector's best epoch and threshold were chosen on the test split; a separate
  validation split is needed.
- Minority examples in the general set were oversampled before splitting, so duplicates
  can appear in both train and test.
- Rule checks cover only hand-written patterns.
- Next: match evaluation inputs to training inputs, then retrain the corrector.
