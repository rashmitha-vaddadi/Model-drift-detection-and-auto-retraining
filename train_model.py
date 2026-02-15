from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle ##this will help in saving the model in byte form in desk
import json
import numpy as np

# Step 1: Load SST-2 dataset
print("Loading SST-2 dataset")
dataset = load_dataset("glue", "sst2") ##sst2 is the data set we will be using , it will classify the input into positive or negative

train_texts = dataset["train"]["sentence"]
train_labels = dataset["train"]["label"]  # 0 = negative, 1 = positive

test_texts = dataset["validation"]["sentence"]
test_labels = dataset["validation"]["label"]

print(f"   length of training samples: {len(train_texts)}")
print(f"   length of test samples {len(test_texts)}")

# Step 2: TF-IDF Vectorization
print("Fitting TF-IDF vectorizer")
vectorizer = TfidfVectorizer(max_features=8000, stop_words="english")
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")

# Step 3: Train Logistic Regression
print("Training model.")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, train_labels)

# Evaluate
train_acc = accuracy_score(train_labels, model.predict(X_train))
test_acc = accuracy_score(test_labels, model.predict(X_test))
print(f"   Train accuracy: {train_acc:.4f}")
print(f"   Test accuracy:  {test_acc:.4f}")

# Step 4: Save everything
print("💾 Saving model, vectorizer, and baseline...")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# Compute baseline distribution (predictions on training data)
train_preds = model.predict(X_train)
baseline = {
    "positive": float(np.mean(train_preds == 1)),
    "negative": float(np.mean(train_preds == 0)),
}

with open("baseline.json", "w") as f:
    json.dump(baseline, f, indent=2)

print(f"   Baseline distribution: {baseline}")
print("Done! Files saved: model.pkl, vectorizer.pkl, baseline.json")