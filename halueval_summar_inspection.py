from datasets import load_dataset

raw_summ = load_dataset("pminervini/HaluEval", "summarization")
print(raw_summ)

df = raw_summ["data"].to_pandas()
print(df.shape)
print(df.columns.tolist())
print(df.head(3))