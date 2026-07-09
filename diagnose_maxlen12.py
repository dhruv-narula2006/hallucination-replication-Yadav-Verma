# ============================================================
# diagnose_maxlen12.py - Isolate MAX_LENGTH vs environment as the cause
# Re-extracts BERT embeddings with the OLD buggy MAX_LENGTH=12,
# on THIS local machine, to see if it reproduces the earlier good match
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import os
import copy
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CACHE_DIR = "./embeddings"

# ---------- Rebuild the same split ----------
raw = load_dataset("HanzhiZhang/Poly-FEVER")
df = raw["train"].to_pandas()
data = df[["en", "Label"]].copy()
data = data.rename(columns={"en": "text", "Label": "label"})
data = data.dropna(subset=["text"])
data = data[data["text"].str.strip() != ""]
data["label"] = data["label"].map({True: 0, False: 1})

train_df, temp_df = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

del raw, df
import gc
gc.collect()

# ---------- Extract with the OLD buggy MAX_LENGTH=12 ----------
OLD_MAX_LENGTH = 12  # intentionally reproducing the bug, for diagnostic comparison only

@torch.no_grad()
def extract_embeddings_test(texts, model_name, batch_size=16, max_length=OLD_MAX_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(DEVICE)
    model.eval()
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Extracting (MAX_LENGTH={max_length})"):
        batch_texts = texts[i:i + batch_size]
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(DEVICE)
        outputs = model(**encoded)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(all_embeddings, axis=0)

print(f"\nExtracting BERT embeddings with MAX_LENGTH={OLD_MAX_LENGTH} (diagnostic only)...")
train_emb = extract_embeddings_test(train_df["text"].tolist(), "bert-base-uncased")
val_emb = extract_embeddings_test(val_df["text"].tolist(), "bert-base-uncased")
test_emb = extract_embeddings_test(test_df["text"].tolist(), "bert-base-uncased")

train_labels = train_df["label"].values
val_labels = val_df["label"].values
test_labels = test_df["label"].values

print(f"Embedding stats (MAX_LENGTH=12): mean={train_emb.mean():.4f}, std={train_emb.std():.4f}")

# ---------- Train ANN, same as before ----------
class ANNClassifier(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=128, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 8
NUM_EPOCHS = 15
PATIENCE = 3

torch.manual_seed(SEED)
model = ANNClassifier().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

train_X = torch.tensor(train_emb, dtype=torch.float32)
train_y = torch.tensor(train_labels, dtype=torch.long)
val_X = torch.tensor(val_emb, dtype=torch.float32).to(DEVICE)
val_y = torch.tensor(val_labels, dtype=torch.long).to(DEVICE)
test_X = torch.tensor(test_emb, dtype=torch.float32).to(DEVICE)
test_y = torch.tensor(test_labels, dtype=torch.long).to(DEVICE)

train_dataset = torch.utils.data.TensorDataset(train_X, train_y)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)

best_val_loss = float("inf")
best_model_state = None
epochs_no_improve = 0

print("\n--- Training (MAX_LENGTH=12 diagnostic) ---")
for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_X.size(0)
    avg_train_loss = total_loss / len(train_dataset)

    model.eval()
    with torch.no_grad():
        val_outputs = model(val_X)
        val_loss = criterion(val_outputs, val_y).item()

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

model.load_state_dict(best_model_state)
model.eval()
with torch.no_grad():
    test_outputs = model(test_X)
    test_preds = torch.argmax(test_outputs, dim=1).cpu().numpy()

test_labels_np = test_y.cpu().numpy()
precision = precision_score(test_labels_np, test_preds, zero_division=0) * 100
recall = recall_score(test_labels_np, test_preds, zero_division=0) * 100
f1 = f1_score(test_labels_np, test_preds, zero_division=0) * 100
accuracy = accuracy_score(test_labels_np, test_preds) * 100

print(f"\n=== RESULT: MAX_LENGTH=12, local machine ===")
print(f"Precision={precision:.2f} | Recall={recall:.2f} | F1={f1:.2f} | Accuracy={accuracy:.2f}")
print(f"\nFor comparison:")
print(f"  Old Colab (MAX_LENGTH=12): Precision=62.20 | Recall=91.65 | F1=74.11 | Accuracy=61.55")
print(f"  New local (MAX_LENGTH=128): Precision=55.31 | Recall=35.90 | F1=43.54 | Accuracy=62.79")