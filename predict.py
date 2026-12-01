
import re
import pandas as pd
import joblib

def url_count(text):
    return len(re.findall(r"https?://|www\.", str(text), flags=re.I))

def keyword_count(text):
    words = ["urgent", "verify", "password", "claim", "prize",
             "suspended", "bank details", "one-time password",
             "refund", "immediately"]
    t = str(text).lower()
    return sum(t.count(word) for word in words)

def has_ip_url(text):
    return int(bool(re.search(
        r"https?://(?:\d{1,3}\.){3}\d{1,3}", str(text)
    )))

def extract_features(frame):
    return pd.DataFrame({
        "url_count": frame["email_text"].apply(url_count),
        "keyword_count": frame["email_text"].apply(keyword_count),
        "has_ip_url": frame["email_text"].apply(has_ip_url)
    })

model = joblib.load("phishing_model.pkl")

email = input("Enter email text: ")

email_data = pd.DataFrame({"email_text": [email]})

prediction = model.predict(email_data)

print("\n===== EMAIL DETECTION RESULT =====")
print("Prediction:", prediction[0])
