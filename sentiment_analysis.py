"""
Amazon Product Review Sentiment Analysis
----------------------------------------
Classifies product reviews as POSITIVE or NEGATIVE using Python, Pandas,
NumPy and Scikit-learn.

Pipeline:
  1. Load review data (your own CSV, or a built-in demo dataset)
  2. Clean the text (lowercase, remove URLs/HTML/punctuation/numbers)
  3. Convert text to numerical features with TF-IDF
  4. Split into train / test sets
  5. Train classifiers (Logistic Regression, Naive Bayes)
  6. Evaluate with accuracy and F1-score
  7. Predict the sentiment of new reviews

Usage:
  python sentiment_analysis.py                          # built-in demo data
  python sentiment_analysis.py --csv reviews.csv --text-col reviewText --rating-col overall
  python sentiment_analysis.py --csv reviews.csv --text-col text --label-col sentiment
"""

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def build_demo_dataset(n=800, seed=RANDOM_STATE):
    """Create a small, labelled demo dataset of product reviews.

    Reviews are assembled from phrase pools, with some mixed-opinion reviews
    and ~4% label noise so the problem is not trivially perfect.
    For real results, use a real dataset with --csv (see README).
    """
    rng = np.random.default_rng(seed)
    products = ["phone", "laptop", "headphones", "charger", "blender", "watch",
                "keyboard", "backpack", "camera", "speaker", "kettle", "mouse"]
    positive = [
        "absolutely love this {p}", "works perfectly and feels great",
        "excellent quality for the price", "highly recommend this {p}",
        "exceeded my expectations", "fast delivery and well packaged",
        "battery life is amazing", "very easy to use and reliable",
        "best purchase i have made this year", "sturdy, stylish and worth every penny",
        "great value, my family loves it", "five stars, would buy again",
        "the {p} is fantastic", "setup was quick and simple",
    ]
    negative = [
        "terrible {p}, stopped working after a week", "waste of money, do not buy",
        "poor quality and feels cheap", "very disappointed with this {p}",
        "broke within days and support was useless", "arrived damaged and late",
        "battery drains way too fast", "complete junk, returning it",
        "does not work as described", "overpriced and unreliable",
        "worst {p} i have ever owned", "one star, would not recommend",
        "the {p} keeps freezing and crashing", "instructions were confusing and it never worked",
    ]
    fillers = ["", "", "honestly", "to be fair", "after two weeks of use", "as a daily user"]

    rows = []
    for _ in range(n):
        label = int(rng.integers(0, 2))               # 1 = positive, 0 = negative
        main, other = (positive, negative) if label else (negative, positive)
        parts = [rng.choice(main) for _ in range(int(rng.integers(1, 3)))]
        if rng.random() < 0.20:                       # mixed opinion
            parts.append("although " + rng.choice(other))
        text = f"{rng.choice(fillers)} {', '.join(parts)}".strip()
        text = text.replace("{p}", str(rng.choice(products)))
        if rng.random() < 0.04:                       # label noise
            label = 1 - label
        rows.append((text, label))
    return pd.DataFrame(rows, columns=["review", "sentiment"])


def load_data(args):
    """Return a DataFrame with columns: review (text), sentiment (1/0)."""
    if not args.csv:
        print("No CSV given -> using the built-in demo dataset.")
        return build_demo_dataset()

    df = pd.read_csv(args.csv)
    df = df.rename(columns={args.text_col: "review"})
    if args.label_col:
        df = df.rename(columns={args.label_col: "sentiment"})
    elif args.rating_col:
        # Ratings 4-5 -> positive, 1-2 -> negative, 3 (neutral) dropped
        df = df[df[args.rating_col] != 3].copy()
        df["sentiment"] = (df[args.rating_col] >= 4).astype(int)
    else:
        raise SystemExit("Provide --label-col or --rating-col with --csv.")
    return df[["review", "sentiment"]]


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------
def clean_text(text):
    """Lowercase and strip URLs, HTML tags, digits and punctuation."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<.*?>", " ", text)                   # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)                # punctuation, digits
    return re.sub(r"\s+", " ", text).strip()


def prepare(df):
    before = len(df)
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates(subset="review").copy()
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() > 0]
    print(f"Rows: {before} -> {len(df)} after cleaning (dropped empty/duplicate reviews)")
    return df


# ---------------------------------------------------------------------------
# 3-6. Features, training, evaluation
# ---------------------------------------------------------------------------
def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(y_test, pred),
                       index=["actual neg", "actual pos"],
                       columns=["pred neg", "pred pos"]))
    print("\nClassification report:")
    print(classification_report(y_test, pred, target_names=["negative", "positive"]))
    return model, acc, f1


def top_words(vectorizer, model, k=8):
    """Show the words that most strongly signal each sentiment."""
    words = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(model.coef_[0])
    print("\nMost NEGATIVE words:", ", ".join(words[order[:k]]))
    print("Most POSITIVE words:", ", ".join(words[order[-k:][::-1]]))


# ---------------------------------------------------------------------------
# 7. Prediction
# ---------------------------------------------------------------------------
def predict_reviews(reviews, vectorizer, model):
    X = vectorizer.transform([clean_text(r) for r in reviews])
    labels = model.predict(X)
    conf = model.predict_proba(X).max(axis=1)
    for review, label, c in zip(reviews, labels, conf):
        tag = "POSITIVE" if label == 1 else "NEGATIVE"
        print(f"  [{tag}  {c:.0%}]  {review}")


def main():
    parser = argparse.ArgumentParser(description="Amazon review sentiment analysis")
    parser.add_argument("--csv", help="path to a reviews CSV file")
    parser.add_argument("--text-col", default="review", help="column holding review text")
    parser.add_argument("--rating-col", help="star-rating column (4-5 positive, 1-2 negative)")
    parser.add_argument("--label-col", help="column already holding 1/0 sentiment")
    parser.add_argument("--interactive", action="store_true", help="type your own reviews at the end")
    args = parser.parse_args()

    print("=" * 52)
    print("  AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
    print("=" * 52)

    df = prepare(load_data(args))
    print("\nClass balance:")
    print(df["sentiment"].map({1: "positive", 0: "negative"}).value_counts().to_string())

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["sentiment"])
    print(f"\nTrain size: {len(X_train_txt)}   Test size: {len(X_test_txt)}")

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(X_train_txt)
    X_test = vectorizer.transform(X_test_txt)
    print(f"TF-IDF features: {X_train.shape[1]}")

    lr, lr_acc, lr_f1 = evaluate("Logistic Regression",
                                 LogisticRegression(max_iter=1000),
                                 X_train, X_test, y_train, y_test)
    _, nb_acc, nb_f1 = evaluate("Naive Bayes", MultinomialNB(),
                                X_train, X_test, y_train, y_test)

    print("\n--- Model comparison ---")
    print(pd.DataFrame({"Accuracy": [lr_acc, nb_acc], "F1-score": [lr_f1, nb_f1]},
                       index=["Logistic Regression", "Naive Bayes"]).round(4))

    top_words(vectorizer, lr)

    print("\n--- Predictions on new reviews ---")
    predict_reviews([
        "Amazing sound quality, totally worth the money!",
        "Stopped working after two days. Very disappointed.",
        "Great design and the battery lasts all day.",
        "Terrible quality, it broke on the first use.",
    ], vectorizer, lr)

    if args.interactive:
        print("\nType a review (blank line to quit):")
        while True:
            text = input("> ").strip()
            if not text:
                break
            predict_reviews([text], vectorizer, lr)


if __name__ == "__main__":
    main()
