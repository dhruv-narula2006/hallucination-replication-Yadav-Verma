from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

def check_leakage(config_name, context_col, correct_col, halluc_col, test_size_frac=0.2, val_size_frac=None, fixed_test=None, fixed_val=None):
    raw = load_dataset("pminervini/HaluEval", config_name)
    df = raw["data"].to_pandas()

    correct_rows = df[[context_col, correct_col]].copy().rename(columns={correct_col: "response"})
    correct_rows["label"] = 0
    halluc_rows = df[[context_col, halluc_col]].copy().rename(columns={halluc_col: "response"})
    halluc_rows["label"] = 1

    data = pd.concat([correct_rows, halluc_rows], ignore_index=True)
    data = data.dropna(subset=[context_col, "response"])

    if fixed_test:
        train_val_df, test_df = train_test_split(data, test_size=fixed_test, random_state=SEED, stratify=data["label"])
        train_df, val_df = train_test_split(train_val_df, test_size=fixed_val, random_state=SEED, stratify=train_val_df["label"])
    else:
        train_df, temp_df = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data["label"])
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"])

    train_ctx = set(train_df[context_col])
    test_ctx = set(test_df[context_col])
    overlap = train_ctx & test_ctx

    print(f"\n=== {config_name} ===")
    print(f"Train contexts: {len(train_ctx)} | Test contexts: {len(test_ctx)}")
    print(f"Overlap: {len(overlap)} ({len(overlap)/len(test_ctx)*100:.1f}% of test contexts also in train)")

check_leakage("dialogue", "dialogue_history", "right_response", "hallucinated_response")
check_leakage("qa", "question", "right_answer", "hallucinated_answer", fixed_test=1000, fixed_val=1000)