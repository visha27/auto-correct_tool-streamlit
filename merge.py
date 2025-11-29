import pandas as pd
import re

# ----------- Step 1: Load your dataset -----------
data = pd.read_csv("datasetnew_cleaned.csv", header=None, names=["text"], encoding="utf-8")

# Remove null rows
data = data.dropna(subset=["text"])

# Remove float/numeric-only lines
data = data[data["text"].apply(lambda x: isinstance(x, str) and not x.replace('.', '', 1).isdigit())]

data = data.reset_index(drop=True)
print("✅ Cleaned dataset size:", len(data))

# ----------- Step 2: Load HermitDave frequency list safely -----------
freq = pd.read_csv("dataset_cleaned.txt", sep=" ", names=["word", "frequency"], encoding="utf-8", engine="python")

# Remove NaN and non-string entries
freq = freq.dropna(subset=["word"])
freq["word"] = freq["word"].astype(str)

# Keep only alphabetic words
freq = freq[freq["word"].apply(lambda x: x.isalpha())]
freq = freq.reset_index(drop=True)
print("✅ Frequency words loaded:", len(freq))

# ----------- Step 3: Extract words from your dataset -----------
user_words = set()
for line in data["text"]:
    words = re.findall(r"\b[a-zA-Z]+\b", line.lower())
    user_words.update(words)

user_df = pd.DataFrame({"word": list(user_words)})
print("✅ Unique words in your dataset:", len(user_df))

# ----------- Step 4: Merge both lists -----------
merged = pd.concat([freq[["word"]], user_df], ignore_index=True).drop_duplicates(subset=["word"])
print("✅ Merged vocabulary size:", len(merged))

# ----------- Step 5: Save the merged file -----------
merged.to_csv("combined_wordlist.csv", index=False, encoding="utf-8")
print("🎉 Saved as combined_wordlist.csv")
