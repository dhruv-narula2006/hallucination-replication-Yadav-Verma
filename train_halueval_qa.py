# ============================================================
# train_halueval_qa.py
# ============================================================

exec(open("train_all.py").read().split("# ---------- Run for both corrected datasets ----------")[0])

qa_results = train_dataset("halueval_qa", force_retrain=True)
print("\n" + "="*60)
print("HALUEVAL QA RESULTS:")
print(qa_results.to_string(index=False))