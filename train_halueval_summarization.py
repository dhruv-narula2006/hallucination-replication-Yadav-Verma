# ============================================================
# train_halueval_summarization.py
# ============================================================

exec(open("train_all.py").read().split("# ---------- Run for both corrected datasets ----------")[0])

summ_results = train_dataset("halueval_summarization", force_retrain=True)
print("\n" + "="*60)
print("HALUEVAL SUMMARIZATION RESULTS:")
print(summ_results.to_string(index=False))