import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import string
import re
import time
import kagglehub
from nltk.corpus import stopwords
import nltk
import warnings

warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# ============================================================================
# CONFIGURATION AND STYLING
# ============================================================================
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📩",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1em;
        margin-bottom: 20px;
    }
    .spam-indicator {
        text-align: center;
        font-size: 2em;
        font-weight: bold;
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
    }
    .spam {
        background-color: #ffcccc;
        color: #cc0000;
    }
    .not-spam {
        background-color: #ccffcc;
        color: #00cc00;
    }
    .confidence {
        text-align: center;
        font-size: 1.3em;
        margin: 15px 0;
        padding: 10px;
        background-color: #f0f0f0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

@st.cache_resource
def load_and_prepare_data():
    """
    Load SMS Spam Collection dataset from Kaggle and prepare it
    Tries multiple datasets, falls back to hardcoded data if needed
    """
    # Try first dataset
    try:
        path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
        df = pd.read_csv(f"{path}/spam.csv", encoding='latin-1')
        df = df[['v1', 'v2']].copy()
        df.columns = ['label', 'message']
        df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        return df
    except Exception as e:
        st.info("First dataset unavailable, trying alternative...")
    
    # Try second dataset
    try:
        path = kagglehub.dataset_download("smayanj/spam-detection-dataset")
        df = pd.read_csv(f"{path}/spam.csv", encoding='latin-1')
        
        # Handle different column names
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df[['v1', 'v2']].copy()
            df.columns = ['label', 'message']
            df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        elif 'label' in df.columns and 'message' in df.columns:
            df = df[['label', 'message']].copy()
            df['label'] = df['label'].map({'ham': 0, 'spam': 1, 'Spam': 1, 'Ham': 0})
        else:
            raise ValueError("Unexpected dataset format")
        
        return df
    except Exception as e:
        st.info("Alternative dataset unavailable, using fallback...")
    
    # Use fallback dataset
    return create_fallback_dataset()

def create_fallback_dataset():
    """
    Create a fallback dataset in case Kaggle download fails
    """
    spam_messages = [
        "WINNER!! As a valued network customer you have been selected to receive a $900 prize reward!",
        "Had your mobile 10 mths? Update to Orange World, call 150 now.",
        "Click here to win a free iPhone!",
        "Send STOP to opt out",
        "Call now to claim your prize",
        "You have won a gift certificate. Claim it now.",
        "Special offer: Get 50% off today!",
        "Limited time offer - act now",
        "Claim your free gift now",
        "You are a winner! Click here to collect",
        "Bank alert: Confirm your details",
        "PayPal: Verify your account immediately"
    ]
    
    ham_messages = [
        "Hey, how are you doing?",
        "Let's meet up tomorrow at noon",
        "I'll be home around 5pm",
        "Thanks for calling me earlier",
        "Do you want to grab lunch?",
        "Meeting at 2pm in conference room",
        "Happy birthday! Hope you have a great day",
        "See you at the party tonight",
        "Just checking in on you",
        "Can you send me that file?",
        "Let me know if you're free this weekend",
        "Thanks for your help yesterday"
    ]
    
    messages = spam_messages + ham_messages
    labels = [1] * len(spam_messages) + [0] * len(ham_messages)
    
    return pd.DataFrame({'label': labels, 'message': messages})

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

def preprocess_text(text):
    """
    Preprocess text by:
    - Converting to lowercase
    - Removing URLs
    - Removing punctuation
    - Removing extra whitespace
    - Removing stopwords
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    text = ' '.join([word for word in words if word not in stop_words])
    
    return text

# ============================================================================
# MODEL TRAINING
# ============================================================================

@st.cache_resource
def train_model():
    """
    Train the Naive Bayes model with TF-IDF vectorizer
    """
    # Load data
    df = load_and_prepare_data()
    
    # Preprocess messages
    df['processed_message'] = df['message'].apply(preprocess_text)
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_message'],
        df['label'],
        test_size=0.2,
        random_state=42,
        stratify=df['label']
    )
    
    # Initialize TF-IDF Vectorizer
    tfidf_vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    
    # Fit and transform training data
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    
    # Train Multinomial Naive Bayes model
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train_tfidf, y_train)
    
    # Calculate accuracy on test set
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, tfidf_vectorizer, accuracy

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_spam(message, model, vectorizer):
    """
    Predict if a message is spam or not
    """
    # Preprocess the message
    processed_message = preprocess_text(message)
    
    # Transform using TF-IDF vectorizer
    message_tfidf = vectorizer.transform([processed_message])
    
    # Get prediction and probability
    prediction = model.predict(message_tfidf)[0]
    probability = model.predict_proba(message_tfidf)[0]
    
    # Get confidence score
    confidence = max(probability) * 100
    
    return prediction, confidence

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

with st.sidebar:
    st.markdown("### 📱 About This App")
    st.markdown("""
    This is a **Spam Message Classifier** that uses machine learning to identify 
    spam messages with high accuracy.
    
    **How it works:**
    - Uses Multinomial Naive Bayes algorithm
    - Text is processed using TF-IDF vectorization
    - Trained on the SMS Spam Collection dataset
    
    **Features:**
    - Real-time spam detection
    - Confidence score display
    - Model accuracy metrics
    """)
    
    st.markdown("---")
    st.markdown("### 👨‍💻 Developer")
    st.markdown("**Built with:** Python, Streamlit, Scikit-learn")
    st.markdown("**Dataset:** UCI SMS Spam Collection")

# ============================================================================
# MAIN APPLICATION
# ============================================================================

# Title
st.markdown('<div class="main-title">📩 Spam Message Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Check if your message is spam or legitimate</div>', unsafe_allow_html=True)

# Load model and vectorizer
with st.spinner('Loading model...'):
    model, vectorizer, accuracy = train_model()

# Display model accuracy
col1, col2, col3 = st.columns(3)
with col2:
    st.metric("Model Accuracy", f"{accuracy:.1%}")

st.markdown("---")

# Text input
user_message = st.text_area(
    "Enter your message:",
    placeholder="Type or paste a message here to check if it's spam...",
    height=100
)

# Example messages
st.markdown("**Quick examples:**")
example_col1, example_col2, example_col3 = st.columns(3)

example_spam = "Congratulations! You've won a $1000 gift card. Click here to claim now!"
example_ham = "Hey, are we still meeting tomorrow at 2pm?"

if example_col1.button("📧 Spam Example"):
    user_message = example_spam
    st.rerun()

if example_col2.button("✉️ Legitimate Example"):
    user_message = example_ham
    st.rerun()

if example_col3.button("🗑️ Clear"):
    user_message = ""
    st.rerun()

st.markdown("---")

# Check button and prediction
if st.button("🔍 Check Message", use_container_width=True, type="primary"):
    if user_message.strip():
        # Show loading spinner
        with st.spinner('Analyzing message...'):
            time.sleep(1)  # Simulate processing
            prediction, confidence = predict_spam(user_message, model, vectorizer)
        
        # Display results
        if prediction == 1:
            st.markdown(
                '<div class="spam-indicator spam">🚨 Spam ❌</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )
            st.warning("⚠️ This message appears to be spam!")
        else:
            st.markdown(
                '<div class="spam-indicator not-spam">✅ Not Spam ✅</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )
            st.success("✓ This message looks legitimate!")
    else:
        st.warning("Please enter a message to check!")

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; font-size: 0.9em;'>"
    "Always verify messages from unknown senders independently."
    "</div>",
    unsafe_allow_html=True
)