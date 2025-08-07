import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample training data (you can modify this later)
corpus = [
    "I love this movie!",
    "This film was terrible.",
    "Absolutely fantastic acting.",
    "Worst movie I have seen.",
    "An amazing experience, I would watch again.",
    "Not good, not bad, just okay."
]

# Train the vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)

# Save the vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Vectorizer saved as vectorizer.pkl")
