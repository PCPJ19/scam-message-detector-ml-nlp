import re
import joblib
import numpy as np
from scipy.sparse import hstack
import gradio as gr

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from textblob import TextBlob


# =========================
# Download NLTK resources
# =========================

print("Downloading NLTK resources...")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# =========================
# Advanced text preprocessor
# =========================

class AdvancedTextPreprocessor:
    """Advanced text preprocessing with multiple techniques."""

    def __init__(self):
        """Initialize preprocessing tools."""
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """Basic cleaning: lowercase, remove special chars, normalize spaces."""
        if not isinstance(text, str):
            return ""

        # Lowercase
        text = text.lower()

        # Keep letters, numbers, spaces and basic punctuation
        text = re.sub(r"[^a-z0-9\s\.\!\?']", " ", text)

        # Normalize whitespace
        text = " ".join(text.split())

        return text

    def tokenize_and_lemmatize(self, text: str) -> str:
        """Tokenize text, remove stopwords and lemmatize tokens."""
        tokens = word_tokenize(text)

        # Remove stopwords and very short tokens
        tokens = [
            token
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]

        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]

        return " ".join(tokens)

    def advanced_preprocess(self, text: str) -> str:
        """Complete preprocessing pipeline."""
        cleaned = self.clean_text(text)
        processed = self.tokenize_and_lemmatize(cleaned)
        return processed

    def analyze_text_complexity(self, text: str) -> dict:
        """Compute text complexity metrics and sentiment."""
        if not isinstance(text, str) or not text.strip():
            return {
                "word_count": 0,
                "sentence_count": 0,
                "avg_sentence_length": 0.0,
                "lexical_diversity": 0.0,
                "polarity": 0.0,
                "subjectivity": 0.0,
            }

        # Tokenize words and split sentences
        words = word_tokenize(text)
        sentences = [s for s in text.split(".") if s.strip()]

        word_count = len(words)
        sentence_count = max(1, len(sentences))
        avg_sentence_length = word_count / sentence_count

        unique_words = len(set(words))
        lexical_diversity = unique_words / max(1, word_count)

        sentiment = TextBlob(text).sentiment

        return {
            "word_count": word_count,
            "sentence_count": sentence_count,
            "avg_sentence_length": avg_sentence_length,
            "lexical_diversity": lexical_diversity,
            "polarity": sentiment.polarity,
            "subjectivity": sentiment.subjectivity,
        }


# Instantiate preprocessor
preprocessor = AdvancedTextPreprocessor()
print("Text preprocessor ready!")


# =========================
# Load models and artifacts
# =========================

print("Loading models and preprocessing artifacts...")

logistic_model = joblib.load("scam_detection_logistic_regression.pkl")
rf_model = joblib.load("scam_detection_random_forest.pkl")

tfidf_scam = joblib.load("tfidf_scam.pkl")
tfidf_response = joblib.load("tfidf_response.pkl")
safe_numerical_features = joblib.load("safe_numerical_features.pkl")

print("All artifacts loaded successfully!")


# =========================
# Prediction helper class
# =========================

class ScamPredictor:
    def __init__(
        self,
        logistic_model,
        rf_model,
        tfidf_scam,
        tfidf_response,
        safe_numerical_features,
        preprocessor,
    ):
        self.logistic_model = logistic_model
        self.rf_model = rf_model
        self.tfidf_scam = tfidf_scam
        self.tfidf_response = tfidf_response
        self.safe_numerical_features = safe_numerical_features
        self.preprocessor = preprocessor

    def predict_single(self, scam_message: str, user_response: str) -> dict:
        """Predict success for a single scam message and user response."""

        # Text preprocessing
        scam_processed = self.preprocessor.advanced_preprocess(scam_message)
        response_processed = self.preprocessor.advanced_preprocess(user_response)

        # Numerical features from complexity analysis
        scam_analysis = self.preprocessor.analyze_text_complexity(scam_message)
        response_analysis = self.preprocessor.analyze_text_complexity(user_response)

        # TF-IDF vectors
        scam_tfidf = self.tfidf_scam.transform([scam_processed])
        response_tfidf = self.tfidf_response.transform([response_processed])

        # Build numeric feature vector using the same order as training
        numerical_values = []
        for feature in self.safe_numerical_features:
            if feature in scam_analysis:
                numerical_values.append(scam_analysis[feature])
            elif feature in response_analysis:
                numerical_values.append(response_analysis[feature])
            else:
                numerical_values.append(0.0)

        numerical_array = np.array(numerical_values).reshape(1, -1)

        # Combine all features
        features_combined = hstack([scam_tfidf, response_tfidf, numerical_array])

        # Model predictions
        lr_pred = self.logistic_model.predict(features_combined)[0]
        lr_proba = float(self.logistic_model.predict_proba(features_combined)[0][1])

        rf_pred = self.rf_model.predict(features_combined)[0]
        rf_proba = float(self.rf_model.predict_proba(features_combined)[0][1])

        ensemble_proba = (lr_proba + rf_proba) / 2.0
        ensemble_pred = 1 if ensemble_proba >= 0.5 else 0

        return {
            "logistic_regression": {
                "prediction": "SUCCESS" if lr_pred == 1 else "FAILURE",
                "confidence": lr_proba,
            },
            "random_forest": {
                "prediction": "SUCCESS" if rf_pred == 1 else "FAILURE",
                "confidence": rf_proba,
            },
            "ensemble": {
                "prediction": "SUCCESS" if ensemble_pred == 1 else "FAILURE",
                "confidence": ensemble_proba,
            },
        }


predictor = ScamPredictor(
    logistic_model,
    rf_model,
    tfidf_scam,
    tfidf_response,
    safe_numerical_features,
    preprocessor,
)

print("Predictor ready!")


# =========================
# Gradio interface function
# =========================

def gradio_predict(scam_message: str, user_response: str):
    """Wrapper used by Gradio UI."""

    if not scam_message.strip():
        return "Please enter a suspicious message.", "", ""

    if not user_response.strip():
        user_response = "(no response provided)"

    result = predictor.predict_single(scam_message, user_response)

    ensemble_pred = result["ensemble"]["prediction"]
    ensemble_conf = result["ensemble"]["confidence"]

    if ensemble_pred == "SUCCESS":
        main_label = "✅ Response seems SAFE / EFFECTIVE"
        advice = (
            "The model thinks this response is likely to protect you. "
            "However, never send money or personal data without independent verification."
        )
    else:
        main_label = "⚠ Response seems RISKY / INEFFECTIVE"
        advice = (
            "Be careful: your response may not protect you. "
            "Do not pay any fees, do not share personal information, "
            "and contact the official institution through trusted channels."
        )

    analysis_text = (
        f"Logistic Regression: {result['logistic_regression']['prediction']} "
        f"(confidence = {result['logistic_regression']['confidence']:.3f})\n"
        f"Random Forest: {result['random_forest']['prediction']} "
        f"(confidence = {result['random_forest']['confidence']:.3f})\n"
        f"Ensemble (average): {ensemble_pred} "
        f"(confidence = {ensemble_conf:.3f})"
    )

    return main_label, analysis_text, advice


# =========================
# Example scenarios
# =========================

EXAMPLES = [
    [
        "You need to pay $100 IMF code fee immediately to receive your salary.",
        "I will verify this with my bank first before paying anything.",
    ],
    [
        "URGENT: Your account will be blocked in 24 hours! Pay $50 service fee now.",
        "This seems suspicious. I will contact my bank using the official website.",
    ],
    [
        "Official Bank Security: Pay $200 verification fee to unlock your account.",
        "I will not pay any fee without official confirmation from the bank.",
    ],
    [
        "My dear friend, I need $1000 for emergency hospital bills, please help.",
        "I am sorry, but I cannot send money without proper verification.",
    ],
]


# =========================
# Build Gradio UI
# =========================

title = "Scam Message Detector – ML & NLP"
description = (
    "Type a suspicious message and your response. "
    "The model will analyze if your reaction is likely to be safe or risky."
)

with gr.Blocks() as demo:
    gr.Markdown(f"# 🔐 {title}")
    gr.Markdown(description)

    with gr.Row():
        with gr.Column():
            scam_input = gr.Textbox(
                label="Suspicious message",
                placeholder="Example: You need to pay $100 verification fee to receive your salary.",
                lines=4,
            )
            response_input = gr.Textbox(
                label="Your response (optional)",
                placeholder="Example: I will verify this with my bank first.",
                lines=3,
            )
            submit_btn = gr.Button("Submit", variant="primary")

            gr.Markdown("### 💡 Try some example scenarios")
            gr.Examples(
                examples=EXAMPLES,
                inputs=[scam_input, response_input],
                label="Click an example to fill the fields",
            )

        with gr.Column():
            result_output = gr.Textbox(
                label="Result",
                interactive=False,
            )
            analysis_output = gr.Textbox(
                label="Model analysis",
                interactive=False,
                lines=5,
            )
            advice_output = gr.Textbox(
                label="Security advice",
                interactive=False,
                lines=4,
            )

    submit_btn.click(
        fn=gradio_predict,
        inputs=[scam_input, response_input],
        outputs=[result_output, analysis_output, advice_output],
    )

if __name__ == "__main__":
    demo.launch()

