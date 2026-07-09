# ============================================================
# extract_halueval_summarization.py - HaluEval Summarization subsection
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

MAX_LENGTH = 512  # paper's explicit spec (Section V.D.4) - not our usual 128
BATCH_SIZE = 8    # lowered further given 512-token sequences need more memory per sample

# ---------- Load and unroll HaluEval Summarization ----------
print("Loading HaluEval Summarization...")
raw = load_dataset("pminervini/HaluEval", "summarization")
df = raw["data"].to_pandas()

# Paper: summary placed FIRST, document SECOND
correct_rows = df[["right_summary", "document"]].copy()
correct_rows = correct_rows.rename(columns={"right_summary": "summary"})
correct_rows["label"] = 0

hallucinated_rows = df[["hallucinated_summary", "document"]].copy()
hallucinated_rows = hallucinated_rows.rename(columns={"hallucinated_summary": "summary"})
hallucinated_rows["label"] = 1

data = pd.concat([correct_rows, hallucinated_rows], ignore_index=True)
data = data.dropna(subset=["summary", "document"])

print(f"Unrolled to {len(data)} total examples")
print(data["label"].value_counts())

# Paper Section V.D.4: 8,000 train / 1,000 val / 1,000 test
train_val_df, test_df = train_test_split(data, test_size=1000, random_state=SEED, stratify=data["label"])
train_df, val_df = train_test_split(train_val_df, test_size=1000, random_state=SEED, stratify=train_val_df["label"])

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

del raw, df, correct_rows, hallucinated_rows, data, train_val_df
import gc
gc.collect()

# ---------- Pair-aware extraction: summary first, document second ----------
@torch.no_grad()
def extract_embeddings_paired(summaries, documents, model_name, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(DEVICE)
    model.eval()

    all_embeddings = []
    for i in tqdm(range(0, len(summaries), batch_size), desc=f"Extracting ({model_name})"):
        batch_summ = summaries[i:i + batch_size]
        batch_doc = documents[i:i + batch_size]
        encoded = tokenizer(
            batch_summ, batch_doc,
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
DATASET_NAME = "halueval_summarization"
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
            summaries = split_df["summary"].tolist()
            documents = split_df["document"].tolist()
            emb = extract_embeddings_paired(summaries, documents, model_name)
            np.save(cache_path, emb)
            print(f"Saved: {cache_path}")

        print(f"  Shape: {emb.shape}")

print("\nDone. HaluEval Summarization embeddings extracted.")