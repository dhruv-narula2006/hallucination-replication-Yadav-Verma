# ============================================================
# extract_wikihades.py - Load Wiki-Hades, build splits, extract embeddings
# CORRECTED: MAX_LENGTH = 128 (was accidentally 12 in the Colab version)
# ============================================================

import torch
import numpy as np
import pandas as pd
import random
import os
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CACHE_DIR = "./embeddings"
os.makedirs(CACHE_DIR, exist_ok=True)

ENCODER_CONFIGS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-base",
}

MAX_LENGTH = 128
BATCH_SIZE = 16

# ---------- Load Wiki-Hades ----------
print("Loading Wiki-Hades...")
raw_wh = load_dataset("tasksource/wiki-hades")

wh_train_df = raw_wh["train"].to_pandas()
wh_val_df = raw_wh["validation"].to_pandas()
# wh_test_df is discarded - all labels are -1 (withheld), confirmed earlier

wh_data = wh_train_df[["replaced", "hallucination"]].copy()
wh_data = wh_data.rename(columns={"replaced": "text", "hallucination": "label"})
wh_data = wh_data.dropna(subset=["text"])
wh_data = wh_data[wh_data["text"].str.strip() != ""]

wh_train_final, wh_val_internal = train_test_split(
    wh_data, test_size=0.15, random_state=SEED, stratify=wh_data["label"]
)

wh_test_final = wh_val_df[["replaced", "hallucination"]].copy()
wh_test_final = wh_test_final.rename(columns={"replaced": "text", "hallucination": "label"})
wh_test_final = wh_test_final.dropna(subset=["text"])
wh_test_final = wh_test_final[wh_test_final["text"].str.strip() != ""]

wh_train_final = wh_train_final.reset_index(drop=True)
wh_val_internal = wh_val_internal.reset_index(drop=True)
wh_test_final = wh_test_final.reset_index(drop=True)

print(f"Train: {len(wh_train_final)} | Internal-Val: {len(wh_val_internal)} | Test: {len(wh_test_final)}")

del raw_wh, wh_train_df, wh_val_df, wh_data
import gc
gc.collect()

# ---------- Extraction function ----------
@torch.no_grad()
def extract_embeddings(texts, model_name, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(DEVICE)
    model.eval()

    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Extracting ({model_name})"):
        batch_texts = texts[i:i + batch_size]
        encoded = tokenizer(
            batch_texts, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt"
        ).to(DEVICE)
        outputs = model(**encoded)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu().numpy())

    del model
    torch.cuda.empty_cache()
    return np.concatenate(all_embeddings, axis=0)

# ---------- Extract for all encoders/splits ----------
DATASET_NAME = "wikihades"
wh_splits = {"train": wh_train_final, "val": wh_val_internal, "test": wh_test_final}

wh_embeddings = {}
wh_labels = {}
for split_name, split_df in wh_splits.items():
    wh_labels[split_name] = split_df["label"].values

for encoder_name, model_name in ENCODER_CONFIGS.items():
    wh_embeddings[encoder_name] = {}
    for split_name, split_df in wh_splits.items():
        cache_path = os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_{split_name}.npy")

        if os.path.exists(cache_path):
            print(f"Loading cached: {cache_path}")
            emb = np.load(cache_path)
        else:
            print(f"Extracting: {encoder_name} / {split_name} ({len(split_df)} samples)")
            texts = split_df["text"].tolist()
            emb = extract_embeddings(texts, model_name)
            np.save(cache_path, emb)
            print(f"Saved: {cache_path}")

        wh_embeddings[encoder_name][split_name] = emb
        print(f"  Shape: {emb.shape}")

np.save(os.path.join(CACHE_DIR, "wikihades_labels_train.npy"), wh_labels["train"])
np.save(os.path.join(CACHE_DIR, "wikihades_labels_val.npy"), wh_labels["val"])
np.save(os.path.join(CACHE_DIR, "wikihades_labels_test.npy"), wh_labels["test"])

print("\nDone. All Wiki-Hades embeddings extracted with corrected MAX_LENGTH=128.")