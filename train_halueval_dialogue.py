# ============================================================
# train_halueval_dialogue.py - Train using train_all.py's shared function
# ============================================================

exec(open("train_all.py").read().split("# ---------- Run for both corrected datasets ----------")[0])

dialogue_results = train_dataset("halueval_dialogue", force_retrain=True)
print("\n" + "="*60)
print("HALUEVAL DIALOGUE RESULTS:")
print(dialogue_results.to_string(index=False))