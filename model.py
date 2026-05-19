import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import joblib

# Load dataset
data = pd.read_csv("spam.csv", sep="\t", names=["label", "message"])

# Convert labels
data['label_num'] = data.label.map({'ham':0, 'spam':1})

# Features and labels
X = data["message"]
y = data["label_num"]

# Text vectorization
cv = CountVectorizer()
X = cv.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save files
joblib.dump(model, "model.pkl")
joblib.dump(cv, "vectorizer.pkl")

print("Spam Detection Model Trained Successfully!")