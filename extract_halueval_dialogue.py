# ============================================================
# extract_halueval_dialogue.py - HaluEval Dialogue subsection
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

# ---------- Load and unroll HaluEval Dialogue ----------
print("Loading HaluEval Dialogue...")
raw = load_dataset("pminervini/HaluEval", "dialogue")
df = raw["data"].to_pandas()

# Unroll: each row -> two labeled examples (paper's "20,000 examples" description)
factual_rows = df[["dialogue_history", "right_response"]].copy()
factual_rows = factual_rows.rename(columns={"right_response": "response"})
factual_rows["label"] = 0  # non-hallucination

hallucinated_rows = df[["dialogue_history", "hallucinated_response"]].copy()
hallucinated_rows = hallucinated_rows.rename(columns={"hallucinated_response": "response"})
hallucinated_rows["label"] = 1  # hallucination

data = pd.concat([factual_rows, hallucinated_rows], ignore_index=True)
data = data.rename(columns={"dialogue_history": "context"})
data = data.dropna(subset=["context", "response"])

print(f"Unrolled to {len(data)} total examples")
print(data["label"].value_counts())

# 80/10/10 split, seed=42
train_df, temp_df = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

del raw, df, factual_rows, hallucinated_rows, data
import gc
gc.collect()

# ---------- Pair-aware extraction (context, response) ----------
@torch.no_grad()
def extract_embeddings_paired(contexts, responses, model_name, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(DEVICE)
    model.eval()

    all_embeddings = []
    for i in tqdm(range(0, len(contexts), batch_size), desc=f"Extracting ({model_name})"):
        batch_contexts = contexts[i:i + batch_size]
        batch_responses = responses[i:i + batch_size]
        encoded = tokenizer(
            batch_contexts, batch_responses,
            padding=True, truncation=True, max_length=max_length,
            return_tensors="pt"
        ).to(DEVICE)
        outputs = model(**encoded)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu().numpy())

    del model
    torch.cuda.empty_cache()
    return np.concatenate(all_embeddings, axis=0)

# ---------- Extract for all encoders/splits ----------
DATASET_NAME = "halueval_dialogue"
splits = {"train": train_df, "val": val_df, "test": test_df}

for split_name, split_df in splits.items():
    np.save(os.path.join(CACHE_DIR, f"{DATASET_NAME}_labels_{split_name}.npy"), split_df["label"].values)

for encoder_name, model_name in ENCODER_CONFIGS.items():
    for split_name, split_df in splits.items():
        cache_path = os.path.join(CACHE_DIR, f"{DATASET_NAME}_{encoder_name}_{split_name}.npy")

        if os.path.exists(cache_path):
            print(f"Loading cached: {cache_path}")
            emb = np.load(cache_path)
        else:
            print(f"Extracting: {encoder_name} / {split_name} ({len(split_df)} samples)")
            contexts = split_df["context"].tolist()
            responses = split_df["response"].tolist()
            emb = extract_embeddings_paired(contexts, responses, model_name)
            np.save(cache_path, emb)
            print(f"Saved: {cache_path}")

        print(f"  Shape: {emb.shape}")

print("\nDone. HaluEval Dialogue embeddings extracted.")