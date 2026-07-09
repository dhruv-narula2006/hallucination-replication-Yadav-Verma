# ============================================================
# fix_halueval_dialogue_split.py - Fix context-level leakage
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
DATASET_NAME = "halueval_dialogue"

print("Reconstructing original dataframes...")
raw = load_dataset("pminervini/HaluEval", "dialogue")
df = raw["data"].to_pandas()

factual_rows = df[["dialogue_history", "right_response"]].copy().rename(columns={"right_response": "response"})
factual_rows["label"] = 0
hallucinated_rows = df[["dialogue_history", "hallucinated_response"]].copy().rename(columns={"hallucinated_response": "response"})
hallucinated_rows["label"] = 1

data = pd.concat([factual_rows, hallucinated_rows], ignore_index=True)
data = data.rename(columns={"dialogue_history": "context"})
data = data.dropna(subset=["context", "response"])

# Reproduce ORIGINAL split to recover row order embeddings were extracted in
old_train_df, old_temp_df = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data["label"])
old_val_df, old_test_df = train_test_split(old_temp_df, test_size=0.50, random_state=SEED, stratify=old_temp_df["label"])
old_train_df = old_train_df.reset_index(drop=True)
old_val_df = old_val_df.reset_index(drop=True)
old_test_df = old_test_df.reset_index(drop=True)

full_dfs = pd.concat([old_train_df, old_val_df, old_test_df], ignore_index=True)

full_embeddings = {}
for encoder_name in ENCODER_CONFIGS.keys():
    train_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_train.npy"))
    val_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_val.npy"))
    test_emb = np.load(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_test.npy"))
    full_embeddings[encoder_name] = np.concatenate([train_emb, val_emb, test_emb], axis=0)

assert len(full_dfs) == full_embeddings["bert"].shape[0], "Row count mismatch!"

print("Creating context-grouped split (no leakage)...")
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
train_val_idx, test_idx = next(gss1.split(full_dfs, groups=full_dfs["context"]))

train_val_dfs = full_dfs.iloc[train_val_idx].reset_index(drop=True)
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.10/0.90, random_state=SEED)
train_idx_rel, val_idx_rel = next(gss2.split(train_val_dfs, groups=train_val_dfs["context"]))

train_idx_final = train_val_idx[train_idx_rel]
val_idx_final = train_val_idx[val_idx_rel]
test_idx_final = test_idx

train_ctx_new = set(full_dfs.iloc[train_idx_final]["context"])
test_ctx_new = set(full_dfs.iloc[test_idx_final]["context"])
overlap_new = train_ctx_new & test_ctx_new
print(f"New train/test context overlap: {len(overlap_new)} (should be 0)")
print(f"New split sizes: train={len(train_idx_final)}, val={len(val_idx_final)}, test={len(test_idx_final)}")

for encoder_name in ENCODER_CONFIGS.keys():
    emb = full_embeddings[encoder_name]
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_train.npy"), emb[train_idx_final])
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_val.npy"), emb[val_idx_final])
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_test.npy"), emb[test_idx_final])

labels_full = full_dfs["label"].values
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_train.npy"), labels_full[train_idx_final])
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_val.npy"), labels_full[val_idx_final])
np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_test.npy"), labels_full[test_idx_final])

print("Done. Dialogue split corrected.")