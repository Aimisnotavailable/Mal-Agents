# train_classifier.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")
print(f"Dataset shape: {df.shape}")

# Separate features and labels
X = df.drop("label", axis=1).values
y = df["label"].values

# Encode labels to integers
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("Labels:", le.classes_)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Save model and label encoder
joblib.dump(model, "model.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\nModel saved as model.pkl, label_encoder.pkl")