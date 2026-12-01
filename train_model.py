import re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import FeatureUnion
import joblib

DATA_FILE = "emails.csv"

def url_count(text):
    return len(re.findall(r"https?://|www\\.", str(text), flags=re.I))

def keyword_count(text):
    words = ["urgent", "verify", "password", "claim", "prize", "suspended",
             "bank details", "one-time password", "refund", "immediately"]
    t = str(text).lower()
    return sum(t.count(word) for word in words)

def has_ip_url(text):
    return int(bool(re.search(r"https?://(?:\\d{1,3}\\.){3}\\d{1,3}", str(text))))

def extract_features(frame):
    return pd.DataFrame({
        "url_count": frame["email_text"].apply(url_count),
        "keyword_count": frame["email_text"].apply(keyword_count),
        "has_ip_url": frame["email_text"].apply(has_ip_url)
    })

data = pd.read_csv(DATA_FILE)
data = data.dropna(subset=["email_text", "label"])
X = data[["email_text"]]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

features = ColumnTransformer([
    ("text", TfidfVectorizer(stop_words="english", ngram_range=(1, 2)), "email_text"),
    ("url_features", Pipeline([
        ("extract", FunctionTransformer(extract_features, validate=False)),
        ("scale", StandardScaler())
    ]), ["email_text"])
])

model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("\\n===== MODEL RESULTS =====")
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("\\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))

ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, labels=["Phishing", "Safe"], cmap="Blues"
)
plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")

joblib.dump(model, "phishing_model.pkl")
print("Trained model saved as phishing_model.pkl")
