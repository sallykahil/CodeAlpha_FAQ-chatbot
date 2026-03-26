import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
 

#preparing the data

# Load FAQs from JSON (recommended).
faqs_path = os.path.join(os.path.dirname(__file__), "faqs.json")
if os.path.exists(faqs_path):
    with open(faqs_path, "r", encoding="utf-8") as f:
        faqs = json.load(f)

#preprocess the data
#check if the required nltk resources are downloaded, if not download them
# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('stopwords')
def download_if_missing(resource, path):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource)

download_if_missing('punkt', 'tokenizers/punkt')
download_if_missing('punkt_tab', 'tokenizers/punkt_tab')
download_if_missing('stopwords', 'corpora/stopwords')


stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
    return " ".join(tokens)

#vectorize the data(converting text to numbers)
questions = [preprocess(faq["question"]) for faq in faqs]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions) 

#match the user input with the questions and return the answer using cosine similarity
#def get_answer(user_input):
#    user_input_processed = preprocess(user_input)
#    user_vector = vectorizer.transform([user_input_processed])
    
#    similarities = cosine_similarity(user_vector, X)
#    best_match_index = similarities.argmax()
    
#    return faqs[best_match_index]["answer"]

#this will avoid giving wrong answers if the user input is not similar to any question in the database

def get_answer(user_input):
    user_input_processed = preprocess(user_input)
    user_vector = vectorizer.transform([user_input_processed])
    
    similarities = cosine_similarity(user_vector, X)
    best_score = similarities.max()
    best_match_index = similarities.argmax()
    
    if best_score < 0.3:
        return "Sorry, I don't understand your question."
    
    return faqs[best_match_index]["answer"]

#example usage
print("Chatbot is running (type 'exit' to stop)")

# while True:
#     user_input = input("You: ")
    
#     if user_input.lower() == "exit":
#         break
    
#     answer = get_answer(user_input)
#     print("Bot:", answer)

from flask import Flask, request, jsonify ,  render_template

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]
    answer = get_answer(user_input)
    return jsonify({"response": answer})
if __name__ == "__main__":
    app.run(debug=True)