# ============================================================
# finalize_results.py - Consolidate all results into one master table
# ============================================================

import pandas as pd
import os

RESULTS_DIR = "./results"

datasets = {
    "PolyFEVER": "polyfever_results.csv",
    "Wiki-Hades": "wikihades_results.csv",
    "FactCHD": "factchd_results.csv",
    "HaluEval-Dialogue": "halueval_dialogue_results.csv",
    "HaluEval-General": "halueval_general_results.csv",
    "HaluEval-QA": "halueval_qa_results.csv",
    "HaluEval-Summarization": "halueval_summarization_results.csv",
}

all_results = []
for display_name, filename in datasets.items():
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.read_csv(path)
    df.insert(0, "dataset", display_name)
    all_results.append(df)

master_df = pd.concat(all_results, ignore_index=True)
master_path = os.path.join(RESULTS_DIR, "master_results.csv")
master_df.to_csv(master_path, index=False)

print(f"Master results saved to: {master_path}")
print(f"Total rows: {len(master_df)} (7 dataset-splits x 18 combos = {7*18} expected)")
print()

# Quick per-dataset summary: best F1 combo
print("Best F1 per dataset:")
for dataset_name in datasets.keys():
    subset = master_df[master_df["dataset"] == dataset_name]
    best_row = subset.loc[subset["f1"].idxmax()]
    print(f"  {dataset_name}: {best_row['encoder']}-{best_row['classifier']} -> F1={best_row['f1']}")