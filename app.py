import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    filtered = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(filtered)

# Sample test input
input_review = input("Enter your review: ")
cleaned_text = preprocess_text(input_review)
vectorized_input = vectorizer.transform([cleaned_text])  # Important: Same vectorizer used during training
prediction = model.predict(vectorized_input)[0]

# Output result
if prediction == 1:
    print("✅ Positive Review 😊")
else:
    print("❌ Negative Review 😞")
