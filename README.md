🔐 Scam Message Detector – Machine Learning & NLP

An advanced scam message detection system that analyzes suspicious messages and user responses using:

Natural Language Processing (NLP)

Machine Learning classification (Logistic Regression + Random Forest)

Text complexity metrics

Sentiment analysis

A hybrid ensemble prediction system

This project identifies whether a user’s response to a scam attempt is SAFE or RISKY, helping prevent fraud and enhance online safety.

🚀 Live Demo

👉 Try the deployed app on HuggingFace Spaces:
https://huggingface.co/spaces/PalateJr/scam-message-detector

The web app includes:

Input for suspicious messages

Input for your response

Real-time scam analysis

Model prediction

Security advice

Clickable example scenarios

📌 Project Overview

This project uses real scam message patterns and NLP techniques to detect:

Fake fees

Urgency tactics

Fake authority claims

Emotional manipulation

Threat messages

Verification scams

Romance & emergency fraud

As well as analyzing:

Text structure

Readability

Sentiment polarity

Lexical diversity

Sentence length & complexity

The result is a robust system that blends linguistic analysis + ML prediction for high accuracy.

🧠 Technologies Used
Category	Tools
Programming	Python
ML Framework	Scikit-Learn
NLP	NLTK, TextBlob
Vectorization	TF-IDF
Deployment	Gradio, HuggingFace Spaces
Model Storage	Joblib
Development	VS Code, Jupyter Notebook
🧮 Machine Learning Models

Trained models include:

Logistic Regression (L2)

Random Forest Classifier

Hybrid Ensemble (mean probability)

Ensemble Advantage

Improves robustness by combining:

LR’s probabilistic stability

RF’s ability to capture non-linear patterns

📊 Features Used
1. TF-IDF Vectors

Scam message vector

User response vector

2. Linguistic Metrics

Computed using a custom class AdvancedTextPreprocessor:

Word count

Sentence count

Avg sentence length

Lexical diversity

Sentiment polarity

Subjectivity

3. Hybrid numerical feature vector

Safely selected features stored in:

safe_numerical_features.pkl

🧹 Preprocessing Pipeline

AdvancedTextPreprocessor performs:

Cleaning

Tokenization

Stop-word removal

Lemmatization

Regex filtering

Sentiment extraction

Complexity analysis

The preprocessing class is also embedded directly in the deployed app.py to avoid pickle load errors on HuggingFace.

🖥 Application Structure
.
├── app.py                        # Gradio web app
├── requirements.txt              # Project dependencies
├── scam_detection_logistic_regression.pkl
├── scam_detection_random_forest.pkl
├── tfidf_scam.pkl
├── tfidf_response.pkl
├── safe_numerical_features.pkl
├── text_preprocessor.pkl         # (Kept for reference)
├── Advanced Scam Message Detection using ML & NLP.ipynb  # Notebook

🖼 User Interface (HuggingFace App)

The UI includes:

Text fields

Submit button

Example scenarios

Real-time inference output

Clear security recommendations

You can add screenshots manually on GitHub after you upload them.

▶️ How to Run Locally
1. Clone the repository
git clone https://github.com/PCPJ19/scam-message-detector-ml-nlp.git
cd scam-message-detector-ml-nlp

2. Create a virtual environment
conda create -n scamdetect python=3.9
conda activate scamdetect

3. Install dependencies
pip install -r requirements.txt

4. Run the web app
python app.py


App will launch at:
👉 http://localhost:7860

💡 Example Scenarios

The app includes four ready-to-test scam scenarios such as:

Fake IMF fees

Urgent bank service fee

Fake "official" verification fee

Emergency money request scams

Users can click any example to auto-fill the fields and test.

👨‍💻 Author

Pedro Palate Jr
Machine Learning & AI Developer
🇵🇹 Based in Portugal