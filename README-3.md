# 🛒 Amazon Product Review Sentiment Analysis (Python + Scikit-learn)

A machine learning application that classifies product reviews as **positive** or **negative**. It covers the whole workflow: text cleaning, feature extraction, training, evaluation and prediction on new reviews.

Built as part of my internship.

## ✨ What it does

1. **Loads** review data from your own CSV, or uses a built-in demo dataset so it runs out of the box
2. **Cleans** text: lowercases, removes URLs, HTML tags, digits and punctuation, and drops empty or duplicate reviews
3. **Converts text to numbers** with TF-IDF (unigrams + bigrams, stop words removed)
4. **Splits** the data into 80% train / 20% test (stratified)
5. **Trains** two classifiers: Logistic Regression and Multinomial Naive Bayes
6. **Evaluates** with accuracy, F1-score, confusion matrix and a classification report
7. **Predicts** the sentiment of new reviews, with a confidence score
8. Shows the **most positive and most negative words** the model learned

## 🧰 Tools

Python · Pandas · NumPy · Scikit-learn · Google Colab / VS Code

## ▶️ How to run

```bash
pip install pandas numpy scikit-learn
python sentiment_analysis.py
```

**With a real Amazon reviews dataset** (for example from Kaggle):

```bash
# CSV with a star-rating column (4-5 = positive, 1-2 = negative, 3 is dropped)
python sentiment_analysis.py --csv reviews.csv --text-col reviewText --rating-col overall

# CSV that already has a 1/0 sentiment column
python sentiment_analysis.py --csv reviews.csv --text-col text --label-col sentiment

# Type your own reviews at the end
python sentiment_analysis.py --interactive
```

**Google Colab:** upload `sentiment_analysis.py` and run `!python sentiment_analysis.py`, or paste the code into a cell.

## 📊 Results (built-in demo dataset)

| Model | Accuracy | F1-score |
|---|---|---|
| Logistic Regression | 0.864 | 0.844 |
| Naive Bayes | 0.880 | 0.865 |

> ⚠️ The built-in dataset is a small, synthetic demo (about 620 reviews after cleaning) with some deliberate noise. These scores show that the pipeline works; they are **not** a benchmark. Run it on a real Amazon reviews dataset for meaningful numbers.

Example predictions:

```
[NEGATIVE  92%]  Stopped working after two days. Very disappointed.
[NEGATIVE  72%]  Terrible quality, it broke on the first use.
```

## 📁 Project structure

```
amazon-review-sentiment-analysis/
├── sentiment_analysis.py
└── README.md
```

## 🚀 Possible improvements

- Train on a large real dataset (100k+ reviews)
- Add a neutral class (3-star reviews)
- Try lemmatization, or models such as Linear SVM
- Tune hyperparameters with GridSearchCV
- Wrap it in a Streamlit web app
