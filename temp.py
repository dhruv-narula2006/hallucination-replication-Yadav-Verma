from datasets import load_dataset

raw_general = load_dataset("pminervini/HaluEval", "general")
df = raw_general["data"].to_pandas()

print(df["hallucination"].value_counts())
print(df["hallucination"].unique())
print(df[["user_query", "chatgpt_response", "hallucination"]].head(3))