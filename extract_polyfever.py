# ============================================================
# extract_polyfever.py - Load PolyFEVER, build splits, extract embeddings
# CORRECTED: MAX_LENGTH = 128 (was accidentally 12 in the buggy version)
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

MAX_LENGTH = 128   # CORRECTED - was 12 due to a paste typo
BATCH_SIZE = 16    # lowered from 32 for T400's ~3GB available VRAM

# ---------- Load and split PolyFEVER ----------
print("Loading PolyFEVER...")
raw = load_dataset("HanzhiZhang/Poly-FEVER")
df = raw["train"].to_pandas()

data = df[["en", "Label"]].copy()
data = data.rename(columns={"en": "text", "Label": "label"})
data = data.dropna(subset=["text"])
data = data[data["text"].str.strip() != ""]

# Label encoding: True (factual) -> 0, False (hallucination) -> 1
data["label"] = data["label"].map({True: 0, False: 1})

train_df, temp_df = train_test_split(
    data, test_size=0.20, random_state=SEED, stratify=data["label"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

del raw, df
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
DATASET_NAME = "polyfever"
splits = {"train": train_df, "val": val_df, "test": test_df}

embeddings = {}
labels = {}
for split_name, split_df in splits.items():
    labels[split_name] = split_df["label"].values

for encoder_name, model_name in ENCODER_CONFIGS.items():
    embeddings[encoder_name] = {}
    for split_name, split_df in splits.items():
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

        embeddings[encoder_name][split_name] = emb
        print(f"  Shape: {emb.shape}")

# Save labels too, so training script doesn't need to reload/re-split the raw dataset
np.save(os.path.join(CACHE_DIR, "polyfever_labels_train.npy"), labels["train"])
np.save(os.path.join(CACHE_DIR, "polyfever_labels_val.npy"), labels["val"])
np.save(os.path.join(CACHE_DIR, "polyfever_labels_test.npy"), labels["test"])

print("\nDone. All PolyFEVER embeddings extracted with corrected MAX_LENGTH=128.")