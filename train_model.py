import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib


# ==============================
# 1. Load Dataset
# ==============================

DATASET_PATH = "dataset/customer_support_tickets.csv"

data = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("Customer Complaint Analyzer - Model Training")
print("=" * 60)

print("\nDataset Shape:", data.shape)

# Remove rows with missing values
data = data.dropna(subset=["Ticket Description", "Ticket Type"])

print("After Cleaning:", data.shape)


# ==============================
# 2. Select Features and Target
# ==============================

X = data["Ticket Description"]
y = data["Ticket Type"]


# ==============================
# 3. Split Dataset
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ==============================
# 4. Create ML Pipeline
# ==============================

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )),

    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])


# ==============================
# 5. Train Model
# ==============================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")


# ==============================
# 6. Evaluate Model
# ==============================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==============================
# 7. Create Model Folder
# ==============================

os.makedirs("model", exist_ok=True)


# ==============================
# 8. Save Model
# ==============================

joblib.dump(model, "model/complaint_model.pkl")

print("\nModel saved successfully!")
print("Location: model/complaint_model.pkl")

print("\n" + "=" * 60)
print("Training Finished Successfully")
print("=" * 60)