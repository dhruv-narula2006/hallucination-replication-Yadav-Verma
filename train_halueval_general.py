# ==================================================================
# train_halueval_general.py
# ==================================================================

exec(open("train_all.py").read().split("# ---------- Run for both corrected datasets ----------")[0])

general_results = train_dataset("halueval_general", force_retrain=True)
print("\n" + "="*60)
print("HALUEVAL GENERAL RESULTS: ")
print(general_results.to_string(index=False))