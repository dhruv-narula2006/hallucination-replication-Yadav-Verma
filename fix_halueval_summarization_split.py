# ============================================================
# fix_halueval_summarization_split.py - Fix document-level leakage
# by regrouping the SAME already-extracted embeddings, no re-extraction needed
# ============================================================

import numpy as np
import pandas as pd
import random
import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split, GroupShuffleSplit

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

CACHE_DIR = "./embeddings"
ENCODER_CONFIGS = {"bert": "bert-base-uncased", "roberta": "roberta-base", "deberta": "microsoft/deberta-base"}

# ---------- Reconstruct the EXACT same row order used during original extraction ----------
print("Reconstructing original dataframes...")
raw = load_dataset("pminervini/HaluEval", "summarization")
df = raw["data"].to_pandas()

correct_rows = df[["right_summary", "document"]].copy()
correct_rows = correct_rows.rename(columns={"right_summary": "summary"})
correct_rows["label"] = 0

hallucinated_rows = df[["hallucinated_summary", "document"]].copy()
hallucinated_rows = hallucinated_rows.rename(columns={"hallucinated_summary": "summary"})
hallucinated_rows["label"] = 1

data = pd.concat([correct_rows, hallucinated_rows], ignore_index=True)
data = data.dropna(subset=["summary", "document"])

# Reproduce the ORIGINAL (leaky) split exactly, to recover the row order
# each embedding file was extracted in
old_train_val_df, old_test_df = train_test_split(data, test_size=1000, random_state=SEED, stratify=data["label"])
old_train_df, old_val_df = train_test_split(old_train_val_df, test_size=1000, random_state=SEED, stratify=old_train_val_df["label"])

old_train_df = old_train_df.reset_index(drop=True)
old_val_df = old_val_df.reset_index(drop=True)
old_test_df = old_test_df.reset_index(drop=True)

print(f"Reconstructed: train={len(old_train_df)}, val={len(old_val_df)}, test={len(old_test_df)}")

# ---------- Load cached embeddings, concatenate in the SAME order (train, val, test) ----------
DATASET_NAME = "halueval_summarization"

full_dfs = pd.concat([old_train_df, old_val_df, old_test_df], ignore_index=True)

full_embeddings = {}
for encoder_name in ENCODER_CONFIGS.keys():
    train_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_train.npy"))
    val_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_val.npy"))
    test_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_test.npy"))
    full_embeddings[encoder_name] = np.concatenate([train_emb, val_emb, test_emb], axis=0)
    print(f"{encoder_name}: reconstructed full embedding set, shape {full_embeddings[encoder_name].shape}")

assert len(full_dfs) == full_embeddings["bert"].shape[0], "Row count mismatch - alignment broken!"

# ---------- NEW split: grouped by document, so paired rows never split across sets ----------
print("\nCreating document-grouped split (no leakage)...")

gss1 = GroupShuffleSplit(n_splits=1, test_size=1000/20000, random_state=SEED)
train_val_idx, test_idx = next(gss1.split(full_dfs, groups=full_dfs["document"]))

train_val_dfs = full_dfs.iloc[train_val_idx].reset_index(drop=True)
test_dfs_new = full_dfs.iloc[test_idx].reset_index(drop=True)
train_val_indices_original = train_val_idx  # keep for embedding indexing

gss2 = GroupShuffleSplit(n_splits=1, test_size=1000/len(train_val_dfs), random_state=SEED)
train_idx_rel, val_idx_rel = next(gss2.split(train_val_dfs, groups=train_val_dfs["document"]))

# Map back to original full_dfs indices
train_idx_final = train_val_idx[train_idx_rel]
val_idx_final = train_val_idx[val_idx_rel]
test_idx_final = test_idx

print(f"New split sizes: train={len(train_idx_final)}, val={len(val_idx_final)}, test={len(test_idx_final)}")

# Verify NO leakage this time
train_docs_new = set(full_dfs.iloc[train_idx_final]["document"])
test_docs_new = set(full_dfs.iloc[test_idx_final]["document"])
overlap_new = train_docs_new & test_docs_new
print(f"Document overlap between new train/test: {len(overlap_new)} (should be 0)")

# ---------- Save corrected embeddings and labels, overwriting old (leaky) files ----------
for encoder_name in ENCODER_CONFIGS.keys():
    emb = full_embeddings[encoder_name]
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_train.npy"), emb[train_idx_final])
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_val.npy"), emb[val_idx_final])
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_test.npy"), emb[test_idx_final])
    print(f"Saved corrected {encoder_name} embeddings.")

labels_full = full_dfs["label"].values
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_train.npy"), labels_full[train_idx_final])
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_val.npy"), labels_full[val_idx_final])
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_test.npy"), labels_full[test_idx_final])

print("\nDone. Summarization split corrected - no document leakage. Ready to retrain.")