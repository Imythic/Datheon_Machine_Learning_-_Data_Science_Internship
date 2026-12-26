# Task 4: NLP Sentiment Classification on Customer Reviews (TF-IDF)

A text classification pipeline that labels movie reviews as **positive** or **negative**, using TF-IDF features with **Multinomial Naive Bayes** and **Logistic Regression**.

**Notebook:** [sentiment_classification.ipynb](sentiment_classification.ipynb). It was run from top to bottom, so all outputs and plots are visible on GitHub.

## What it does

1. Loads the NLTK `movie_reviews` corpus: 2,000 IMDb reviews, 1,000 positive and 1,000 negative
2. Cleans each review: regex removal of HTML tags and punctuation, lowercasing, NLTK stopword removal (negations such as *not* and *never* are kept) and WordNet lemmatisation
3. Converts the text to vectors with `TfidfVectorizer(max_features=5000)` inside a pipeline, so the vocabulary comes from the training data only
4. Trains `MultinomialNB` and `LogisticRegression` on an 80/20 stratified split, and benchmarks them on the test set and with 5-fold cross-validation
5. Plots confusion matrices and the most positive and negative words
6. Provides `predict_sentiment(text)`, which returns the label and the model's confidence for any phrase, plus an optional interactive input loop

## Results (400 test reviews)

| Model | Test accuracy | 5-fold CV accuracy | F1 (macro) |
|---|---|---|---|
| Multinomial Naive Bayes | 0.818 | 0.828 ± 0.015 | 0.817 |
| **Logistic Regression** | **0.825** | **0.843 ± 0.015** | **0.825** |

```python
>>> predict_sentiment("This was the worst movie I have ever seen, boring and badly written.")
('negative', 0.788)
```

The main weakness is negation: "Not bad at all, actually quite enjoyable" is predicted negative, because each word is counted on its own. Word pairs (`ngram_range=(1, 2)`) would be the next step.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook sentiment_classification.ipynb
```

The first cell downloads the NLTK data it needs (`movie_reviews`, `stopwords`, `wordnet`).
