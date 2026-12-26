"""Export the Task 4 Logistic Regression model to JSON for the browser demo (site/model.json).

Trains the same pipeline as the notebook (same cleaning, split and random_state), then writes
the TF-IDF vocabulary, idf weights, coefficients and a word -> lemma map, so the website can
run predict_sentiment() in JavaScript with the same result as Python.

    python export_model.py
"""
import json
import re
from pathlib import Path

import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

for pkg in ["movie_reviews", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)
from nltk.corpus import movie_reviews, stopwords
from nltk.stem import WordNetLemmatizer

RANDOM_STATE = 42
lemmatizer = WordNetLemmatizer()
NEGATIONS = {"not", "no", "nor", "never", "don", "didn", "doesn", "isn", "wasn", "aren", "weren",
             "won", "wouldn", "couldn", "shouldn", "hasn", "haven", "hadn"}
STOPWORDS = set(stopwords.words("english")) - NEGATIONS


def tokens(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return [t for t in text.split() if t not in STOPWORDS and len(t) > 1]


def clean_text(text):
    return " ".join(lemmatizer.lemmatize(t) for t in tokens(text))


df = pd.DataFrame(
    [(movie_reviews.raw(fid), cat) for cat in movie_reviews.categories() for fid in movie_reviews.fileids(cat)],
    columns=["review", "sentiment"])
df["clean"] = df["review"].apply(clean_text)
df["label"] = (df["sentiment"] == "pos").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE)

model = Pipeline([("tfidf", TfidfVectorizer(max_features=5000)),
                  ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
model.fit(X_train, y_train)
print("test accuracy:", round(model.score(X_test, y_test), 3))

tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
vocab = tfidf.get_feature_names_out().tolist()
in_vocab = set(vocab)

# Map every word form seen in the corpus to its lemma, but only where the lemma is in the vocabulary.
# A browser can't run WordNet, so this lets it lemmatise any word the model can actually use.
forms = {t for review in df["review"] for t in tokens(review)} | set(vocab)
lemmas = {w: lemmatizer.lemmatize(w) for w in sorted(forms)}
lemmas = {w: l for w, l in lemmas.items() if l in in_vocab and l != w}

out = {
    "vocab": vocab,
    "idf": [round(float(x), 6) for x in tfidf.idf_],
    "coef": [round(float(x), 6) for x in clf.coef_[0]],
    "intercept": float(clf.intercept_[0]),
    "stopwords": sorted(STOPWORDS),
    "lemmas": lemmas,
}
path = Path(__file__).resolve().parent.parent / "site" / "model.json"
path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print(f"wrote {path} ({path.stat().st_size // 1024} KB, {len(vocab)} words, {len(lemmas)} lemma mappings)")

for text in ["An absolutely wonderful film, the acting was brilliant and the story moved me.",
             "This was the worst movie I have ever seen, boring and badly written.",
             "Not bad at all, actually quite enjoyable."]:
    print(f"{model.predict_proba([clean_text(text)])[0][1]:.4f}  {text}")
