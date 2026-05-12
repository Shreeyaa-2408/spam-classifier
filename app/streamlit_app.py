import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)

# ---- load saved model and tfidf ----
model = joblib.load('../models/best_spam_model.pkl')
tfidf = joblib.load('../models/tfidf_vectorizer.pkl')

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

# ---- cleaning function ----
def clean_message(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[\+]?[0-9][\d\-\s]{8,}', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.encode('ascii', 'ignore').decode('ascii')
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
        and len(word) > 2
    ]
    return ' '.join(words)

# ---- app layout ----
st.set_page_config(
    page_title="Indian SMS Spam Detector",
    page_icon="📱",
    layout="centered"
)

st.title("📱 Indian SMS Spam Detector")
st.write("Paste any SMS or email below to check if it is spam.")

# text input box
message = st.text_area(
    "Enter your message here:",
    height=150,
    placeholder="e.g. FREE 1GB Jio data! Click here to claim..."
)

# predict button
if st.button("Check Message", use_container_width=True):
    if message.strip() == '':
        st.warning("Please enter a message first.")
    else:
        cleaned   = clean_message(message)
        tfidf_in  = tfidf.transform([cleaned])
        prediction = model.predict(tfidf_in)[0]

        if prediction == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is HAM (Not Spam)")

        with st.expander("See cleaned version of your message"):
            st.write(cleaned)

# example messages
st.divider()
st.subheader("Try these Indian examples:")

examples = [
    "FREE 1GB data for Jio users! Click here before midnight",
    "Your OTP for SBI login is 482910. Valid for 10 minutes",
    "Bhai kal cricket dekhne aana ghar pe, 7 baje",
    "Congratulations! You won Rs 50000 lucky draw. Claim now",
]

for example in examples:
    if st.button(example[:55] + "...", use_container_width=True):
        st.write("**Message:**", example)
        cleaned    = clean_message(example)
        tfidf_in   = tfidf.transform([cleaned])
        prediction = model.predict(tfidf_in)[0]
        if prediction == 1:
            st.error("🚨 SPAM")
        else:
            st.success("✅ HAM")