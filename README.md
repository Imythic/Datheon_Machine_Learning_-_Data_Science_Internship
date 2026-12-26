# Datheon Machine Learning & Data Science Internship

This repo holds three completed tasks (1, 2 and 4) of the four in the internship syllabus. Each task has its own folder with a Jupyter notebook, a README and a `requirements.txt`. Every notebook was run from top to bottom, so all metrics and plots are visible directly on GitHub.

| Task | Folder | Models | Main result |
|---|---|---|---|
| **1. Multi-Class Benchmark Classification Pipeline (Wine)** | [Task1_Wine_Classification](Task1_Wine_Classification/) | Logistic Regression, Decision Tree | 97.2% test accuracy (Logistic Regression) |
| **2. Real Estate Housing Price Prediction (Ridge & Lasso)** | [Task2_Housing_Price_Regression](Task2_Housing_Price_Regression/) | OLS, Ridge (L2), Lasso (L1) | R² 0.608, RMSE ≈ $71.6k |
| **4. NLP Sentiment Classification on Reviews (TF-IDF)** | [Task4_Sentiment_Classification_NLP](Task4_Sentiment_Classification_NLP/) | Multinomial Naive Bayes, Logistic Regression | 82.5% test accuracy (Logistic Regression) |

## Task 1: Wine classification
[wine_classification.ipynb](Task1_Wine_Classification/wine_classification.ipynb) works with the scikit-learn Wine dataset: 178 wines, 13 features and 3 cultivars. It covers a Seaborn pairplot, an 80/20 stratified split and `StandardScaler`, then trains Logistic Regression and a Decision Tree. The benchmark includes accuracy, precision, recall and F1, confusion matrix heatmaps and decision boundary plots.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.972 | 0.978 | 0.967 | 0.971 |
| Decision Tree | 0.944 | 0.958 | 0.939 | 0.946 |

## Task 2: California housing price regression
[housing_regression.ipynb](Task2_Housing_Price_Regression/housing_regression.ipynb) uses 20,640 districts. It fills the missing `total_bedrooms` values with the median, adds ratio and interaction features, and checks multicollinearity with a correlation heatmap and VIF. Numeric columns are scaled, and `ocean_proximity` is one-hot encoded. OLS is compared with Ridge and Lasso, each tuned with `GridSearchCV` over 20 alpha values. There are predicted-vs-actual and residual plots.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| OLS | 71,649 | 51,567 | 0.6082 |
| Ridge (alpha 1.44) | 71,661 | 51,578 | 0.6081 |
| Lasso (alpha 12.7) | 71,671 | 51,581 | 0.6080 |

## Task 4: Sentiment classification with TF-IDF
[sentiment_classification.ipynb](Task4_Sentiment_Classification_NLP/sentiment_classification.ipynb) uses 2,000 NLTK movie reviews. The text is cleaned (HTML and punctuation removed, lowercased, stopwords removed, lemmatised), then turned into vectors with `TfidfVectorizer(max_features=5000)`. It trains Multinomial Naive Bayes and Logistic Regression, and includes a `predict_sentiment()` helper for your own phrases.

| Model | Test accuracy | 5-fold CV accuracy |
|---|---|---|
| Multinomial Naive Bayes | 0.818 | 0.828 |
| Logistic Regression | 0.825 | 0.843 |

## Website and live demo

[site/](site/) is a static website deployed on Vercel. It has a page for each project, the three notebooks exported as HTML, and a **live sentiment demo**. In the demo, the trained Task 4 model runs in the browser, with the same cleaning, lemmatisation and TF-IDF steps as the notebook. [export_model.py](Task4_Sentiment_Classification_NLP/export_model.py) exports the model to `site/model.json`. The JavaScript version gives exactly the same probabilities as scikit-learn, checked to 4 decimal places.

## Run any task

```bash
cd Task1_Wine_Classification        # or Task2_... / Task4_...
pip install -r requirements.txt
jupyter notebook
```

Tools: Python 3.12, scikit-learn, Pandas, NumPy, Seaborn, Matplotlib, statsmodels and NLTK.
