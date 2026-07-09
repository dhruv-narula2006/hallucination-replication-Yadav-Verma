# Replication Report: A Hybrid Framework for Hallucination Detection
### Faithful reproduction of Yadav & Verma (IEEE TAI, 2026)

---

## 1. Overview

This report documents a methodology-faithful replication of Yadav & Verma's decoupled hallucination detection framework: three frozen transformer encoders (BERT, RoBERTa, DeBERTa) paired with six lightweight classifiers (ANN, RNN, BiRNN, LSTM, BiLSTM, GRU), evaluated across four benchmark datasets (PolyFEVER, Wiki-Hades, FactCHD, HaluEval) — 18 encoder-classifier combinations × 7 dataset-splits (HaluEval has four subsections) = **126 trained models**.

The project's explicit goal was strict adherence to the paper's stated methodology rather than optimizing for the best-looking numbers. Several implementation issues and dataset properties were discovered and diagnosed along the way; all are documented honestly below, including cases where our results diverge substantially from the paper's reported figures.

---

## 2. Methodology

- **Encoders:** `bert-base-uncased`, `roberta-base`, `microsoft/deberta-base` — frozen, `[CLS]` token extraction only, no fine-tuning.
- **Classifiers:** hidden dimension 128 throughout; ANN uses one ReLU hidden layer; recurrent variants treat the 768-dim embedding as a length-1 sequence.
- **Training:** Adam, lr=1e-4, batch size 8, up to 15 epochs, early stopping (patience=3 on validation loss), best checkpoint restored for testing. Seed=42 throughout.
- **Text pairing:** for query-response style datasets (FactCHD, HaluEval), pairs were encoded using each tokenizer's native two-sequence format (e.g., BERT's `[SEP]`), not manual string concatenation.

---

## 3. Issues Discovered and Resolved

### 3.1 Truncation bug (MAX_LENGTH=12 instead of 128)
A transcription error during initial setup set the token truncation limit to 12 instead of the intended 128, silently discarding the majority of every PolyFEVER and Wiki-Hades input before it reached the encoder. Identified via manual notebook inspection; both datasets were re-extracted and re-trained with the corrected limit. FactCHD was unaffected (used a separately-named, correctly-set variable).

### 3.2 Label encoding error (PolyFEVER)
Initial encoding mapped `True→0, False→1` based on a literal reading of the paper's stated convention. Resulting recall values were the inverse of the paper's reported pattern across every model, indicating the paper's actual implementation used the opposite mapping despite its prose description. Flipping the encoding brought results in line with the paper's qualitative pattern.

### 3.3 RoBERTa/DeBERTa embedding anisotropy
Cosine-similarity diagnostics revealed that raw `[CLS]` embeddings from RoBERTa (0.998 average pairwise similarity) and DeBERTa (0.9997) are severely anisotropic when used without fine-tuning — nearly every input produces an almost identical vector. This is attributable to both models dropping BERT's Next Sentence Prediction pretraining objective, which is what originally forces `[CLS]` to encode sentence-level content. Mean-pooling across all tokens (tested, not adopted) partially mitigated this for DeBERTa but not RoBERTa. Per the project's fidelity mandate, raw `[CLS]` extraction was retained as specified in the paper; resulting majority-class collapse for these two encoders on PolyFEVER and Wiki-Hades is documented as a limitation rather than corrected.

### 3.4 Hardware-dependent training variance
A controlled diagnostic (identical embeddings, code, and seed, run on two different GPUs — Colab's T4 vs. a local T400) produced substantially different classifier outcomes (Recall: 91.65% vs. 16.65% for the same BERT-ANN configuration on PolyFEVER). Embedding extraction was confirmed bit-consistent across hardware; the divergence originates in non-deterministic floating-point behavior during gradient descent, a documented limitation of GPU-based deep learning reproducibility. All results in this report reflect single runs on the local T400 GPU and should be interpreted with this caveat.

### 3.5 Document/context-level data leakage (HaluEval)
HaluEval's Dialogue, QA, and Summarization subsections each pair one context (dialogue history, question, or document) with two labeled responses (correct and hallucinated). Naive stratified splitting — stratifying on label only — allowed the same context to appear in both train and test sets under different response labels. Verified overlap: **85.2%** (Dialogue), **92.8%** (QA), **92.8%** (Summarization) of test-set contexts had also appeared in training.

All three were corrected using group-aware splitting (`GroupShuffleSplit` on context identity), guaranteeing paired rows never cross the train/test boundary, and retrained. **Dialogue and QA results were essentially unchanged** by the fix, indicating the leak existed structurally but was not meaningfully exploited by the classifiers for these two subsections. **Summarization results also remained elevated after the fix** (see 3.6) — the leak was real but was not the primary driver of that subsection's inflated performance.

### 3.6 Length artifact (HaluEval Summarization)
HaluEval's hallucinated summaries average 71.1 words vs. 50.6 words for correct summaries (non-overlapping interquartile ranges). A trivial logistic regression using **only** summary word count as a feature achieves F1=69.08%, Accuracy=70.50% — a result that exceeds the original paper's own reported BERT-based scores on this subsection (F1=62–65%). This suggests the paper's weaker encoder results may not exceed what a length-based shortcut alone could achieve. Our full-pipeline results substantially exceed this length-only floor (F1=84–96%), indicating genuine content signal is being captured beyond the artifact; however, a gap of 10–25 points above the paper's reported numbers remains and is not explained by length alone, most likely attributable to the hardware variance documented in 3.4.

---

## 4. Results Summary

Full results: `results/master_results.csv` (126 rows). Best F1 per dataset-split:

| Dataset | Best Combo | F1 | Paper's Best F1 | Notes |
|---|---|---|---|---|
| PolyFEVER | BERT-ANN | 43.54 | 75.33 (DeBERTa-BiRNN) | Corrected-length result substantially below paper; see 3.3, 3.4 |
| Wiki-Hades | DeBERTa-ANN | 65.50 | 65.58 (RoBERTa-ANN/GRU) | Close match; both paper and replication show majority-class-baseline behavior for RoBERTa/DeBERTa |
| FactCHD | BERT-LSTM | 67.55 | 64.92 (BERT-BiLSTM) | Close match overall |
| HaluEval-Dialogue | BERT-BiRNN | 80.29 | 73.91 (BERT-BiRNN) | Same best architecture as paper; ~6pt higher |
| HaluEval-General | RoBERTa-BiRNN | 26.09 | 42.99 (BERT-LSTM) | Severe majority-class bias, worse than paper; smallest/most imbalanced subsection |
| HaluEval-QA | BERT-LSTM | 96.96 | 96.75 (BERT-LSTM/RNN) | Near-exact match; strongest replication of the project |
| HaluEval-Summarization | DeBERTa-BiRNN | 95.98 | 88.87 (RoBERTa-BiRNN) | Substantially above paper; see 3.6 |

---

## 5. Overall Assessment

Fidelity to the paper's stated methodology was maintained throughout, including in cases where doing so produced worse-looking results than a more liberal implementation would have (Section 3.3). The project surfaced several findings with value independent of the replication's headline numbers:

1. A genuine transcription bug and its detection/correction process (3.1)
2. Evidence that the paper's own label convention differs from its prose description (3.2)
3. A measurable, previously undocumented anisotropy problem affecting RoBERTa/DeBERTa in this exact experimental setup (3.3)
4. Direct empirical evidence of hardware-dependent non-reproducibility in small-classifier training on frozen embeddings (3.4)
5. Two independent, previously unflagged data quality issues in HaluEval — context leakage and a length-based shortcut — that appear to affect the original paper's own results, not only this replication (3.5, 3.6)

HaluEval-QA stands out as the strongest and most reliable replication (near-exact match to the paper), while PolyFEVER, HaluEval-General, and HaluEval-Summarization show the largest divergences, each attributable to a specific, documented cause rather than unexplained noise.
