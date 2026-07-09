# Hallucination Detection Replication — Yadav & Verma (IEEE TAI, 2026)

A methodology-faithful replication of *"A Hybrid Framework for Hallucination Detection in Large Language Models"* (Yadav & Verma, IEEE Transactions on Artificial Intelligence, 2026) — frozen transformer encoders (BERT, RoBERTa, DeBERTa) paired with lightweight downstream classifiers (ANN, RNN, BiRNN, LSTM, BiLSTM, GRU), evaluated across four hallucination detection benchmarks.

**126 models trained** (3 encoders × 6 classifiers × 7 dataset-splits) with strict adherence to the paper's stated hyperparameters and architecture. Several implementation issues and dataset artifacts were discovered along the way and are documented transparently — see [`FINDINGS.md`](FINDINGS.md) for the full technical writeup.

## Paper

Sourabh Yadav and Nishchal K. Verma, "A Hybrid Framework for Hallucination Detection in Large Language Models," *IEEE Transactions on Artificial Intelligence*, 2026. DOI: [10.1109/TAI.2026.3653354](https://doi.org/10.1109/TAI.2026.3653354)

## Datasets

| Dataset | Rows (train/val/test) | Task |
|---|---|---|
| PolyFEVER | 62,376 / 7,797 / 7,798 | Factual claim verification |
| Wiki-Hades | 7,440 / 1,314 / 1,000 | Wikipedia span hallucination |
| FactCHD | 43,675 / 7,708 / 6,960 | Fact-conflicting hallucination |
| HaluEval — Dialogue | 15,998 / 2,002 / 2,000 | Dialogue response hallucination |
| HaluEval — General | 3,507 / 500 / 500 | ChatGPT response hallucination |
| HaluEval — QA | 18,000 / 1,000 / 1,000 | Question-answering hallucination |
| HaluEval — Summarization | 18,000 / 1,000 / 1,000 | Summary factual consistency |

## Methodology

- **Encoders:** frozen `bert-base-uncased`, `roberta-base`, `microsoft/deberta-base`; `[CLS]` token extraction only, no fine-tuning.
- **Classifiers:** hidden dimension 128; ANN (one ReLU hidden layer), RNN, BiRNN, LSTM, BiLSTM, GRU (each treating the 768-dim embedding as a length-1 sequence).
- **Training:** Adam, lr=1e-4, batch size 8, up to 15 epochs, early stopping (patience=3 on validation loss), best checkpoint restored for test evaluation. Seed=42 throughout.
- **Pair-encoded inputs** (FactCHD, HaluEval): each tokenizer's native sentence-pair format (e.g., BERT's `[SEP]`), not manual string concatenation.

## Repository Structure

```
├── extract_*.py              # Embedding extraction per dataset (encoder forward pass, cached to disk)
├── fix_halueval_*_split.py   # Corrects context-level data leakage (see FINDINGS.md §3.5)
├── train_*.py                # Classifier training + evaluation per dataset
├── train_all.py              # Shared classifier architectures + training loop, reused across scripts
├── finalize_results.py       # Consolidates all results into results/master_results.csv
├── diagnose_maxlen12.py      # Diagnostic: isolates truncation bug vs. hardware variance
├── results/                  # Per-dataset and master result CSVs (126 rows total)
├── notebooks/                # Original exploratory Colab notebook
└── FINDINGS.md                # Full technical writeup of issues found and resolved
```

`embeddings/` (cached `.npy` files, ~2GB total) is excluded via `.gitignore` — regenerate via the `extract_*.py` scripts, or see below.

## Reproducing

```bash
python -m venv venv
venv\Scripts\activate        # or source venv/bin/activate on Linux/Mac
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets scikit-learn pandas numpy tqdm

python extract_polyfever.py       # repeat for each dataset
python train_all.py               # trains PolyFEVER + Wiki-Hades
python train_factchd_final.py
python train_halueval_dialogue.py # repeat for general/qa/summarization
python finalize_results.py
```

Each `extract_*.py` script caches embeddings to `embeddings/` and skips re-extraction on subsequent runs. Each `train_*.py` skips retraining if a results CSV already exists for that dataset.

## Key Findings

Full details in [`FINDINGS.md`](FINDINGS.md). Summary:

1. **Truncation bug** — an early transcription error set `MAX_LENGTH=12` instead of 128, silently discarding most input text for two datasets. Found, fixed, re-run.
2. **Label convention mismatch** — PolyFEVER's `True`/`False` → hallucination-class mapping required inversion from the paper's literal prose description to match its actual reported results.
3. **RoBERTa/DeBERTa anisotropy** — raw `[CLS]` embeddings from both encoders are nearly identical across all inputs when unfine-tuned (cosine similarity >0.998), a consequence of dropping BERT's NSP pretraining objective. Documented as a limitation rather than worked around, per the project's fidelity mandate.
4. **Hardware-dependent training variance** — identical embeddings, code, and seed produced substantially different classifier outcomes across two different GPUs, a documented limitation of GPU floating-point non-determinism.
5. **Data leakage in HaluEval** — Dialogue, QA, and Summarization subsections pair one context with two responses; naive splitting let the same context appear in both train and test (85–93% overlap). Corrected via group-aware splitting.
6. **Length artifact in HaluEval Summarization** — hallucinated summaries average 40% longer than correct ones; a length-only baseline classifier exceeds the original paper's own reported BERT results on this subsection.

## Results

Full results: [`results/master_results.csv`](results/master_results.csv) (126 rows: 7 dataset-splits × 18 encoder-classifier combinations).

| Dataset | Best Combo (ours) | F1 | Paper's Best F1 |
|---|---|---|---|
| PolyFEVER | BERT-ANN | 43.54 | 75.33 |
| Wiki-Hades | DeBERTa-ANN | 65.50 | 65.58 |
| FactCHD | BERT-LSTM | 67.55 | 64.92 |
| HaluEval-Dialogue | BERT-BiRNN | 80.29 | 73.91 |
| HaluEval-General | RoBERTa-BiRNN | 26.09 | 42.99 |
| HaluEval-QA | BERT-LSTM | 96.96 | 96.75 |
| HaluEval-Summarization | DeBERTa-BiRNN | 95.98 | 88.87 |

## Author

Dhruv Narula ([@dhruv-narula2006](https://github.com/dhruv-narula2006)) — Research Intern, NIT Jalandhar.