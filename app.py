import os
import re
import pickle
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, SimpleRNN, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Configuration
# -----------------------------
MODEL_FILE = "spam_model.keras"
TOKENIZER_FILE = "tokenizer.pkl"

MAX_WORDS = 5000
MAX_LEN = 50


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -----------------------------
# Train Model
# -----------------------------
def train_model():

    print("Training Model...")

    df = pd.read_csv("spam.csv", encoding="latin-1")

    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })

    df["message"] = df["text"].apply(clean_text)

    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(df["message"])

    sequences = tokenizer.texts_to_sequences(df["message"])

    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post"
    )

    y = df["label"]

    with open(TOKENIZER_FILE, "wb") as f:
        pickle.dump(tokenizer, f)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Sequential()

    model.add(
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=128
        )
    )

    model.add(SimpleRNN(128))

    model.add(Dense(32, activation="relu"))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )

    model.save(MODEL_FILE)

    loss, accuracy = model.evaluate(X_test, y_test)

    print("Accuracy:", accuracy)

    predictions = (model.predict(X_test) > 0.5).astype(int)

    print(classification_report(y_test, predictions))
    print(confusion_matrix(y_test, predictions))


# -----------------------------
# Prediction Function
# -----------------------------
def predict_sms(message):

    model = load_model(MODEL_FILE)

    with open(TOKENIZER_FILE, "rb") as f:
        tokenizer = pickle.load(f)

    message = clean_text(message)

    sequence = tokenizer.texts_to_sequences([message])

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    probability = model.predict(sequence, verbose=0)[0][0]

    if probability > 0.5:
        return "🚨 Spam", probability
    else:
        return "✅ Ham", 1 - probability


# -----------------------------
# Train only if model doesn't exist
# -----------------------------
if not os.path.exists(MODEL_FILE):
    train_model()


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩"
)

st.title("📩 SMS Spam Classifier")

st.write("### Many-to-One RNN Example")

message = st.text_area(
    "Enter SMS Message"
)

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        prediction, probability = predict_sms(message)

        st.success(prediction)

        st.write(
            "Confidence:",
            f"{probability*100:.2f}%"
        )