"""
Amazon Reviews Word2Vec Training
Author: Rahul Kumar

This script trains a Word2Vec model on Amazon product reviews.
It performs text preprocessing, builds vocabulary, trains embeddings,
and demonstrates similarity queries between words.
"""

# Install required libraries (run once)
# pip install gensim python-Levenshtein pandas

import pandas as pd
import gensim
from gensim.models import Word2Vec

# ---------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------

# Dataset Link:
# http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Cell_Phones_and_Accessories_5.json.gz

# Read JSON dataset
df = pd.read_json("Cell_Phones_and_Accessories_5.json", lines=True)

print("Dataset Shape:", df.shape)
print("Sample Review:\n", df.reviewText.iloc[0])


# ---------------------------------------------------
# 2. Text Preprocessing & Tokenization
# ---------------------------------------------------

"""
gensim.utils.simple_preprocess performs:
- Lowercasing
- Removing punctuation
- Tokenizing text into words
"""

review_tokens = df["reviewText"].apply(gensim.utils.simple_preprocess)

print("\nTokenized Review Example:")
print(review_tokens.iloc[0])


# ---------------------------------------------------
# 3. Initialize Word2Vec Model
# ---------------------------------------------------

"""
Parameters:
window=10  -> context window size
min_count=2 -> ignore rare words
workers=4 -> number of CPU threads
vector_size=100 -> embedding size
"""

model = Word2Vec(
    window=10,
    min_count=2,
    workers=4,
    vector_size=100
)


# ---------------------------------------------------
# 4. Build Vocabulary
# ---------------------------------------------------

model.build_vocab(review_tokens, progress_per=1000)

print("\nVocabulary Size:", len(model.wv))


# ---------------------------------------------------
# 5. Train Word2Vec Model
# ---------------------------------------------------

model.train(
    review_tokens,
    total_examples=model.corpus_count,
    epochs=model.epochs
)

print("\nModel Training Completed")


# ---------------------------------------------------
# 6. Save the Model
# ---------------------------------------------------

model.save("amazon_reviews_word2vec.model")

print("Model Saved Successfully")


# ---------------------------------------------------
# 7. Find Similar Words
# ---------------------------------------------------

print("\nWords similar to 'bad':")
print(model.wv.most_similar("bad"))


# ---------------------------------------------------
# 8. Word Similarity Examples
# ---------------------------------------------------

sim1 = model.wv.similarity("cheap", "inexpensive")
sim2 = model.wv.similarity("great", "good")

print("\nSimilarity Scores:")
print("cheap vs inexpensive:", sim1)
print("great vs good:", sim2)


# ---------------------------------------------------
# 9. Example Vector Representation
# ---------------------------------------------------

print("\nVector representation of word 'phone':")
print(model.wv["phone"])
