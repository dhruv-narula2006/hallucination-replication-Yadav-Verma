# ============================================================
# diagnose.py - Verbose training diagnostic for one combo (bert-ANN, PolyFEVER)
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import random
import copy
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")

CACHE_DIR = "./embeddings"

# Load PolyFEVER BERT embeddings + labels
train_emb = np.load(f"{CACHE_DIR}/polyfever_bert_train.npy")
val_emb = np.load(f"{CACHE_DIR}/polyfever_bert_val.npy")
test_emb = np.load(f"{CACHE_DIR}/polyfever_bert_test.npy")
train_labels = np.load(f"{CACHE_DIR}/polyfever_labels_train.npy")
val_labels = np.load(f"{CACHE_DIR}/polyfever_labels_val.npy")
test_labels = np.load(f"{CACHE_DIR}/polyfever_labels_test.npy")

print(f"Train: {train_emb.shape} | Val: {val_emb.shape} | Test: {test_emb.shape}")
print(f"Train label distribution: {np.bincount(train_labels)}")

# Embedding sanity check - compare stats to what we saw on Colab
print(f"\nEmbedding stats:")
print(f"  mean: {train_emb.mean():.4f} | std: {train_emb.std():.4f}")
print(f"  min: {train_emb.min():.4f} | max: {train_emb.max():.4f}")

# Classifier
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

print("\n--- Training ---")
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
        val_preds = torch.argmax(val_outputs, dim=1).cpu().numpy()
        val_acc = (val_preds == val_labels).mean() * 100
        val_pred_dist = np.bincount(val_preds, minlength=2)

    print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} "
          f"| Val Acc: {val_acc:.2f}% | Val Pred Distribution: {val_pred_dist}")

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

print(f"\nFinal test metrics: Precision={precision:.2f} | Recall={recall:.2f} | F1={f1:.2f} | Accuracy={accuracy:.2f}")
print(f"Test prediction distribution: {np.bincount(test_preds, minlength=2)}")
print(f"Test true label distribution: {np.bincount(test_labels_np, minlength=2)}")