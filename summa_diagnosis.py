from datasets import load_dataset
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

raw = load_dataset("pminervini/HaluEval", "summarization")
df = raw["data"].to_pandas()

right_lens = df["right_summary"].str.split().str.len()
halluc_lens = df["hallucinated_summary"].str.split().str.len()

lengths = np.concatenate([right_lens.values, halluc_lens.values]).reshape(-1, 1)
labels = np.concatenate([np.zeros(len(right_lens)), np.ones(len(halluc_lens))])

X_train, X_test, y_train, y_test = train_test_split(
    lengths, labels, test_size=0.2, random_state=42, stratify=labels
)

clf = LogisticRegression().fit(X_train, y_train)
preds = clf.predict(X_test)

precision = precision_score(y_test, preds) * 100
recall = recall_score(y_test, preds) * 100
f1 = f1_score(y_test, preds) * 100
accuracy = accuracy_score(y_test, preds) * 100

print(f"Length-only baseline (single feature: word count):")
print(f"Precision={precision:.2f} | Recall={recall:.2f} | F1={f1:.2f} | Accuracy={accuracy:.2f}")