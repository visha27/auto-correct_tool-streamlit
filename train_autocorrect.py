# import pandas as pd
# from difflib import SequenceMatcher
# import pickle

# # 1️⃣ Load dataset
# data = pd.read_csv("dataset_cleaned.txt")

# # Check columns
# if "wrong" not in data.columns or "correct" not in data.columns:
#     raise ValueError("Dataset must have 'wrong' and 'correct' columns!")

# # 2️⃣ Create correction dictionary
# correction_dict = dict(zip(data["wrong"], data["correct"]))

# # 3️⃣ Simple function: find closest match using SequenceMatcher
# def correct_word(word):
#     best_match = None
#     highest_ratio = 0
#     for wrong, correct in correction_dict.items():
#         ratio = SequenceMatcher(None, word, wrong).ratio()
#         if ratio > highest_ratio:
#             best_match = correct
#             highest_ratio = ratio
#     return best_match if highest_ratio > 0.7 else word  # threshold

# # 4️⃣ Save trained data (model)
# with open("trained_model2.pkl", "wb") as f:
#     pickle.dump(correction_dict, f)

# print("✅ Training complete! Model saved as trained_model.pkl")














# import pandas as pd
# import re
# from difflib import SequenceMatcher
# import pickle

# # ----------------------------
# # STEP 1 — Load merged wordlist
# # ----------------------------
# df = pd.read_csv("combined_wordlist.csv", encoding="utf-8")

# # Drop any NaN or blank rows
# df = df.dropna(subset=["word"])
# df["word"] = df["word"].astype(str).str.strip().str.lower()

# # Make unique vocabulary
# vocab = sorted(set(df["word"].tolist()))
# print(f"✅ Vocabulary size after cleaning: {len(vocab)}")

# # ----------------------------
# # STEP 2 — Define correction function
# # ----------------------------
# def correct_word(word):
#     """Return the most similar word from vocab based on SequenceMatcher ratio"""
#     word = word.lower()
#     best_match = word
#     highest = 0.0
#     for v in vocab:
#         score = SequenceMatcher(None, word, v).ratio()
#         if score > highest:
#             highest = score
#             best_match = v
#     return best_match

# # ----------------------------
# # STEP 3 — Test a few examples
# # ----------------------------
# test_words = ["animel", "cat", "becaus", "recieve", "tommorow"]
# for w in test_words:
#     print(f"{w} -> {correct_word(w)}")

# # ----------------------------
# # STEP 4 — Save trained vocabulary
# # ----------------------------
# with open("autocorrect_model.pkl", "wb") as f:
#     pickle.dump(vocab, f)

# print("🎉 Model trained and saved as autocorrect_model.pkl")







# ---------------------------------------------------
# Train autocorrect_model.pkl using final_corrections_50k.csv
# ---------------------------------------------------

import pandas as pd
import pickle
from difflib import SequenceMatcher
import re
import os

DATA_PATH = r"C:\Users\Visha\Downloads\archive\final_corrections_50k.csv"
MODEL_PATH = r"C:\Users\Visha\Downloads\archive\autocorrect_model.pkl"

print("📌 Loading dataset...")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Clean dataset
df = df.dropna(subset=["wrong", "correct"])
df["wrong"] = df["wrong"].astype(str).str.strip().str.lower()
df["correct"] = df["correct"].astype(str).str.strip().str.lower()

# Filter out non-alphabet words
df = df[df["wrong"].str.match(r"^[a-zA-Z ]+$")]
df = df[df["correct"].str.match(r"^[a-zA-Z ]+$")]

print("✔ Dataset loaded:", len(df), "rows")

# ------------------------------------------
# BUILD VOCABULARY
# ------------------------------------------

print("📌 Building vocabulary...")

vocab = set()

for w in df["wrong"].tolist() + df["correct"].tolist():
    for token in w.split():
        vocab.add(token.lower())

vocab = sorted(list(vocab))

print("✔ Vocabulary size:", len(vocab))

# ------------------------------------------
# TRAINING LOGIC
# ------------------------------------------

print("📌 Training autocorrect model...")

# We'll store:
# - direct corrections (wrong → correct)
# - vocabulary
# - a similarity corrector function

correction_dict = dict(zip(df["wrong"], df["correct"]))

# function for correction
def correct_word(word):
    word = word.lower()

    # direct correction first
    if word in correction_dict:
        return correction_dict[word]

    # similarity correction fallback
    best_match = word
    best_ratio = 0.0

    for v in vocab:
        r = SequenceMatcher(None, word, v).ratio()
        if r > best_ratio:
            best_ratio = r
            best_match = v

    return best_match

# ------------------------------------------
# SAVE TRAINED MODEL
# ------------------------------------------

model = {
    "vocab": vocab,
    "correction_dict": correction_dict
}

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print("🎉 Training complete!")
print("📦 Saved model to:", MODEL_PATH)
