from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd

SEED = 42
raw = load_dataset("pminervini/HaluEval", "summarization")
df = raw["data"].to_pandas()

correct_rows = df[["right_summary", "document"]].copy()
correct_rows["label"] = 0
hallucinated_rows = df[["hallucinated_summary", "document"]].copy()
hallucinated_rows["label"] = 1
correct_rows = correct_rows.rename(columns={"right_summary": "summary"})
hallucinated_rows = hallucinated_rows.rename(columns={"hallucinated_summary": "summary"})

data = pd.concat([correct_rows, hallucinated_rows], ignore_index=True)
data = data.dropna(subset=["summary", "document"])

train_val_df, test_df = train_test_split(data, test_size=1000, random_state=SEED, stratify=data["label"])
train_df, val_df = train_test_split(train_val_df, test_size=1000, random_state=SEED, stratify=train_val_df["label"])

train_docs = set(train_df["document"])
test_docs = set(test_df["document"])
val_docs = set(val_df["document"])

overlap_train_test = train_docs & test_docs
overlap_train_val = train_docs & val_docs

print(f"Unique documents in train: {len(train_docs)}")
print(f"Unique documents in test: {len(test_docs)}")
print(f"Documents appearing in BOTH train and test: {len(overlap_train_test)}")
print(f"Documents appearing in BOTH train and val: {len(overlap_train_val)}")
print(f"Percentage of test documents also seen in train: {len(overlap_train_test) / len(test_docs) * 100:.1f}%")