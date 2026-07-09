# ============================================================
# train_factchd_final.py - Rebuild FactCHD labels, then train using
# the same generic train_dataset() function from train_all.py
# ============================================================

import numpy as np
import pandas as pd
import random
import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

CACHE_DIR = "./embeddings"

# ---------- Rebuild FactCHD labels (same split logic as before) ----------
print("Rebuilding FactCHD labels...")
raw_fc = load_dataset("zjunlp/FactCHD")
fc_train_df = raw_fc["train"].to_pandas()
fc_test_df = raw_fc["test"].to_pandas()

fc_data = fc_train_df[["query", "response", "label"]].copy()
fc_data["label"] = fc_data["label"].map({"FACTUAL": 0, "NON-FACTUAL": 1})
fc_data = fc_data.dropna(subset=["query", "response"])

fc_test_data = fc_test_df[["query", "response", "label"]].copy()
fc_test_data["label"] = fc_test_data["label"].map({"FACTUAL": 0, "NON-FACTUAL": 1})
fc_test_data = fc_test_data.dropna(subset=["query", "response"])

fc_train_final, fc_val_final = train_test_split(
    fc_data, test_size=0.15, random_state=SEED, stratify=fc_data["label"]
)
fc_train_final = fc_train_final.reset_index(drop=True)
fc_val_final = fc_val_final.reset_index(drop=True)
fc_test_final = fc_test_data.reset_index(drop=True)

print(f"Train: {len(fc_train_final)} | Val: {len(fc_val_final)} | Test: {len(fc_test_final)}")

# Save labels in the naming convention train_dataset() expects
np.save(os.path.join(CACHE_DIR, "factchd_labels_train.npy"), fc_train_final["label"].values)
np.save(os.path.join(CACHE_DIR, "factchd_labels_val.npy"), fc_val_final["label"].values)
np.save(os.path.join(CACHE_DIR, "factchd_labels_test.npy"), fc_test_final["label"].values)

print("Labels saved.")

del raw_fc, fc_train_df, fc_test_df, fc_data, fc_test_data
import gc
gc.collect()

# ---------- Now train using the same function from train_all.py ----------
import sys
sys.path.insert(0, ".")
exec(open("train_all.py").read().split("# ---------- Run for both corrected datasets ----------")[0])

factchd_results = train_dataset("factchd", force_retrain=True)
print("\n" + "="*60)
print("FACTCHD RESULTS:")
print(factchd_results.to_string(index=False))