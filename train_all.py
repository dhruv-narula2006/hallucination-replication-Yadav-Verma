# ============================================================
# train_all.py - Retrain PolyFEVER and Wiki-Hades with corrected embeddings
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import os
import copy
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CACHE_DIR = "./embeddings"
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

ENCODER_CONFIGS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-base",
}

# ---------- Classifier architectures ----------
INPUT_DIM = 768
HIDDEN_DIM = 128
NUM_CLASSES = 2

class ANNClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

class RNNClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        _, h_n = self.rnn(x)
        h_n = h_n.squeeze(0)
        return self.fc(h_n)

class BiRNNClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        _, h_n = self.rnn(x)
        h_n = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.fc(h_n)

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        _, (h_n, c_n) = self.lstm(x)
        h_n = h_n.squeeze(0)
        return self.fc(h_n)

class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        _, (h_n, c_n) = self.lstm(x)
        h_n = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.fc(h_n)

class GRUClassifier(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        _, h_n = self.gru(x)
        h_n = h_n.squeeze(0)
        return self.fc(h_n)

CLASSIFIER_REGISTRY = {
    "ANN": ANNClassifier, "RNN": RNNClassifier, "BiRNN": BiRNNClassifier,
    "LSTM": LSTMClassifier, "BiLSTM": BiLSTMClassifier, "GRU": GRUClassifier,
}

# ---------- Training function ----------
LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 8
NUM_EPOCHS = 15
PATIENCE = 3

def train_and_evaluate(model, train_emb, train_labels, val_emb, val_labels,
                        test_emb, test_labels, verbose=False):
    model = model.to(DEVICE)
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

        if verbose:
            print(f"  Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                if verbose:
                    print(f"  Early stopping at epoch {epoch+1}")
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

    result = {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2),
        "accuracy": round(accuracy, 2),
    }
    return result

# ---------- Generic training runner ----------
def train_dataset(dataset_name, force_retrain=False):
    print(f"\n{'='*60}\nTraining: {dataset_name}\n{'='*60}")

    results_path = os.path.join(RESULTS_DIR, f"{dataset_name}_results.csv")

    if os.path.exists(results_path) and not force_retrain:
        print(f"Found existing results, loading: {results_path}")
        return pd.read_csv(results_path)

    # Load embeddings and labels
    embeddings = {}
    labels = {}
    for encoder_name in ENCODER_CONFIGS.keys():
        embeddings[encoder_name] = {}
        for split_name in ["train", "val", "test"]:
            path = os.path.join(CACHE_DIR, f"{dataset_name}_{encoder_name}_{split_name}.npy")
            embeddings[encoder_name][split_name] = np.load(path)

    for split_name in ["train", "val", "test"]:
        label_path = os.path.join(CACHE_DIR, f"{dataset_name}_labels_{split_name}.npy")
        labels[split_name] = np.load(label_path)

    results = []
    for encoder_name in ENCODER_CONFIGS.keys():
        train_emb = embeddings[encoder_name]["train"]
        val_emb = embeddings[encoder_name]["val"]
        test_emb = embeddings[encoder_name]["test"]

        for clf_name, clf_class in CLASSIFIER_REGISTRY.items():
            print(f"Training: {encoder_name}-{clf_name} ...")
            torch.manual_seed(SEED)
            model = clf_class()

            metrics = train_and_evaluate(
                model, train_emb, labels["train"], val_emb, labels["val"],
                test_emb, labels["test"], verbose=False
            )
            metrics["encoder"] = encoder_name
            metrics["classifier"] = clf_name
            results.append(metrics)
            print(f"  -> Precision: {metrics['precision']} | Recall: {metrics['recall']} "
                  f"| F1: {metrics['f1']} | Accuracy: {metrics['accuracy']}")

    results_df = pd.DataFrame(results)
    results_df = results_df[["encoder", "classifier", "precision", "recall", "f1", "accuracy"]]
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results to: {results_path}")
    return results_df

# ---------- Run for both corrected datasets ----------
# force_retrain=True since embeddings changed - old CSVs (if any) are stale
polyfever_results = train_dataset("polyfever", force_retrain=True)
wikihades_results = train_dataset("wikihades", force_retrain=True)

print("\n" + "="*60)
print("POLYFEVER RESULTS:")
print(polyfever_results.to_string(index=False))
print("\nWIKIHADES RESULTS:")
print(wikihades_results.to_string(index=False))