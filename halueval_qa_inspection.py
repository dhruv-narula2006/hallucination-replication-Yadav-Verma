from datasets import load_dataset

raw_qa = load_dataset("pminervini/HaluEval", "qa")
print(raw_qa)

df = raw_qa["data"].to_pandas()
print(df.shape)
print(df.columns.tolist())
print(df.head(3))