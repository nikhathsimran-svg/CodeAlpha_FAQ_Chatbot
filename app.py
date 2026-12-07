
import streamlit as st
import pandas as pd
import nltk
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="ShopAssist - FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
    color: #263449;
}

.main-title {
    text-align: center;
    color: #263B63 !important;
    font-size: 35px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #52627A !important;
    font-size: 16px;
    margin-bottom: 25px;
}

div[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    border-radius: 12px;
    padding: 12px;
    border: 1px solid #DCE3ED;
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] li {
    color: #263449 !important;
}

section[data-testid="stSidebar"] {
    background-color: #EAF0F8;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #263449 !important;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #C9D5E8;
    background-color: #FFFFFF;
    color: #263B63 !important;
    font-weight: 500;
}

div.stButton > button:hover {
    background-color: #E8EFFB;
    border-color: #5478B8;
    color: #263B63 !important;
}

div[data-testid="stChatInput"] textarea {
    color: #263449 !important;
    background-color: #FFFFFF !important;
    caret-color: #263449;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #64748B !important;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🤖 ShopAssist</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your Smart Online Shopping Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🛍️ ShopAssist")

    st.write("Your shopping support assistant.")

    st.markdown("---")

    st.subheader("What I can help with")

    st.write("📦 Order Tracking")
    st.write("💳 Payment Methods")
    st.write("🚚 Delivery Information")
    st.write("🔄 Returns and Refunds")
    st.write("👤 Account Support")

    st.markdown("---")

    st.caption(
        "Powered by NLTK, TF-IDF and Cosine Similarity"
    )

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to ShopAssist. "
                "How can I help you today?"
            )
        }]

        st.rerun()


# ---------------- LOAD FAQ DATASET ----------------

@st.cache_data
def load_faqs():

    data = pd.read_csv("faqs.csv")

    if not {"question", "answer"}.issubset(data.columns):
        raise ValueError(
            "faqs.csv must contain question and answer columns."
        )

    return data.dropna(subset=["question", "answer"])


faqs = load_faqs()


# ---------------- TEXT PREPROCESSING ----------------

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    tokens = nltk.wordpunct_tokenize(text)

    return " ".join(tokens)


# ---------------- PREPARE FAQ QUESTIONS ----------------

faq_questions = faqs["question"].tolist()

processed_questions = [
    preprocess_text(question)
    for question in faq_questions
]


# ---------------- TF-IDF VECTORIZATION ----------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(
    processed_questions
)


# ---------------- GREETING DETECTION ----------------

greetings = [
    "hi",
    "hello",
    "hey",
    "how are you",
    "how are you doing",
    "good morning",
    "good afternoon",
    "good evening",
    "whats up",
    "what is up"
]


# ---------------- FIND BEST MATCHING ANSWER ----------------

def get_answer(user_question):

    processed_input = preprocess_text(user_question)

    if not processed_input.strip():
        return "Please enter a question."

    # Handle greetings separately
    if processed_input in greetings:

        return (
            "Hello! 👋 I'm doing great. "
            "I'm ShopAssist, your online shopping assistant. "
            "How can I help you with your shopping today?"
        )

    # Convert user question into TF-IDF vector
    user_vector = vectorizer.transform(
        [processed_input]
    )

    # Check whether the question contains any known FAQ terms
    if user_vector.nnz == 0:

        return (
            "Sorry, I can only help with online shopping-related "
            "questions. Please ask me about orders, payments, "
            "delivery, returns or account support."
        )

    # Calculate cosine similarity
    similarities = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match = similarities.argmax()

    best_score = similarities[0][best_match]

    # Reject unrelated or weakly matching questions
    if best_score < 0.30:

        return (
            "Sorry, I couldn't understand your question. "
            "I can only help with online shopping-related questions. "
            "Please ask about orders, payments, delivery, "
            "returns, refunds or account support."
        )

    # Return the closest matching answer
    return faqs.iloc[best_match]["answer"]


# ---------------- INITIALIZE CHAT HISTORY ----------------

if "messages" not in st.session_state:

    st.session_state.messages = [{
        "role": "assistant",
        "content": (
            "Hello! 👋 Welcome to ShopAssist. "
            "How can I help you today?"
        )
    }]


# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    avatar = (
        "👤"
        if message["role"] == "user"
        else "🤖"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.write(message["content"])


# ---------------- SUGGESTED QUESTIONS ----------------

st.markdown("### 💡 Frequently Asked Questions")

st.caption("Choose a question to get started.")

suggestions = [
    "How can I track my order?",
    "What payment methods are accepted?",
    "What is your return policy?",
    "How can I get a refund?",
    "How long does delivery take?",
    "How can I cancel my order?"
]

columns = st.columns(2)

for index, question in enumerate(suggestions):

    with columns[index % 2]:

        if st.button(
            question,
            key=f"suggestion_{index}",
            use_container_width=True
        ):

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            response = get_answer(question)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

            st.rerun()


# ---------------- CHAT INPUT ----------------

user_input = st.chat_input(
    "💬 Ask your shopping question..."
)

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    response = get_answer(user_input)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'ShopAssist | Smart FAQ Chatbot'
    '<br>Built with Python and Streamlit'
    '</div>',
    unsafe_allow_html=True
)
