import nltk
nltk.download('punkt')
nltk.download('stopwords')

import streamlit as st
import pickle 
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .spam-detected {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        border: 3px solid #c44569;
    }
    .not-spam {
        background: linear-gradient(135deg, #26de81 0%, #20bf6b 100%);
        color: white;
        border: 3px solid #0fb9b1;
    }
    .input-section {
        background: black;
        padding: 2rem;
        border-radius: 15px;
        border: 2px solid #e9ecef;
        margin: 2rem 0;
    }
    .stats-container {
        display: flex;
        justify-content: space-around;
        margin: 2rem 0;
    }
    .stat-box {
        background: black;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: 1px solid #dee2e6;
    }
    .footer {
        text-align: center !important;
        margin-top: 3rem !important;
        padding: 1rem !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border-radius: 15px !important;
        border: 2px solid #5a6fd8 !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
        background-color: #667eea !important;
    }
    
    /* Additional specific styling to override Streamlit defaults */
    div.footer {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        background-color: #667eea !important;
    }
    
    div.footer p {
        color: white !important;
        margin: 0 !important;
    }
</style>
""", unsafe_allow_html=True)

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# Load the model and vectorizer with error handling
try:
    tk = pickle.load(open("vectorizer.pkl", 'rb'))
    model = pickle.load(open("model.pkl", 'rb'))
except Exception as e:
    st.error(f"Error loading model files: {str(e)}")
    st.stop()

# Main header
st.markdown("""
<div class="main-header">
    <h1>SMS Spam Detection Model</h1>
    <p>Advanced AI-powered spam detection using machine learning</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## About")
    st.markdown("""
    This SMS Spam Detection model uses:
    - **TF-IDF Vectorization** for text processing
    - **Multinomial Naive Bayes** for prediction
    - **NLTK** for natural language processing
    
    **Model Performance:**
    - Accuracy: 97.29%
    - Precision: 97.56%
    """)
    
    st.markdown("## Dataset Info")
    st.markdown("""
    - **Total SMS**: 5,169
    - **Spam Messages**: 653 (12.63%)
    - **Legitimate Messages**: 4,516 (87.37%)
    """)
    
    st.markdown("## How to Use")
    st.markdown("""
    1. Enter your SMS message
    2. Click 'Analyze Message'
    3. Get instant spam detection results
    """)

# Main content
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    # Input section
    st.markdown("""
    <div class="input-section">
        <h3>Enter SMS Message</h3>
    </div>
    """, unsafe_allow_html=True)
    
    input_sms = st.text_area(
        "Message",
        placeholder="Type or paste your SMS message here...",
        height=120,
        help="Enter the SMS message you want to analyze for spam detection"
    )
    
    # Analyze button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        analyze_btn = st.button(
            'Analyze Message',
            type="primary",
            use_container_width=True,
            help="Click to analyze the message for spam detection"
        )

# Prediction logic
if analyze_btn:
    if input_sms.strip() == "":
        st.warning("Please enter an SMS message to analyze.")
    else:
        try:
            with st.spinner("Analyzing message..."):
                # 1. preprocess
                transformed_sms = transform_text(input_sms)
                # 2. vectorize
                vector_input = tk.transform([transformed_sms])
                # 3. predict
                result = model.predict(vector_input)[0]
                # 4. Display
                
                st.markdown("## Analysis Results")
                
                if result == 1:
                    st.markdown("""
                    <div class="prediction-box spam-detected">
                        SPAM DETECTED!
                    </div>
                    """, unsafe_allow_html=True)
                    st.warning("This message appears to be spam based on our analysis.")
                else:
                    st.markdown("""
                    <div class="prediction-box not-spam">
                        NOT SPAM
                    </div>
                    """, unsafe_allow_html=True)
                    st.success("This message appears to be legitimate.")
                
                # Statistics
                st.markdown("## Message Analysis")
                col_stat1, col_stat2, col_stat3 = st.columns(3)
                
                with col_stat1:
                    st.metric("Characters", len(input_sms))
                
                with col_stat2:
                    st.metric("Words", len(input_sms.split()))
                
                with col_stat3:
                    st.metric("Sentences", len(input_sms.split('.')))
                
                # Show the transformed text for debugging
                with st.expander("View Processed Text"):
                    st.markdown("**Original Message:**")
                    st.info(input_sms)
                    st.markdown("**Processed Text:**")
                    st.code(transformed_sms)
                    
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            st.write("Please try a different message or contact support.")
