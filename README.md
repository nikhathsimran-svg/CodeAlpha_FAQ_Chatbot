
# 🤖 ShopAssist – FAQ Chatbot

ShopAssist is an AI-powered Frequently Asked Questions (FAQ) chatbot developed using Python and Streamlit. It helps users get instant answers to common online shopping-related questions.

The chatbot uses Natural Language Processing (NLP), TF-IDF vectorization, and Cosine Similarity to identify the most relevant FAQ and provide an appropriate response.

## ✨ Features

- Interactive chatbot interface using Streamlit.
- FAQ dataset containing questions and answers.
- Text preprocessing using NLTK.
- TF-IDF vectorization for text representation.
- Cosine Similarity to find the closest matching FAQ.
- Greeting detection.
- Handles unrelated questions with fallback responses.
- Suggested questions for quick interaction.
- Chat history and clear chat option.

## 🛠️ Technologies Used

- Python
- Streamlit
- NLTK
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity

## 📁 Project Structure

```text
CodeAlpha_FAQ_Chatbot/
│
├── app.py
├── faqs.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nikhathsimran-svg/CodeAlpha_FAQ_Chatbot.git
```

### 2. Navigate to the project folder

```bash
cd CodeAlpha_FAQ_Chatbot
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 How It Works

1. The chatbot loads FAQ questions and answers from `faqs.csv`.
2. User questions and FAQ questions are cleaned and preprocessed using NLTK.
3. TF-IDF converts the text into numerical vectors.
4. Cosine Similarity compares the user's question with stored FAQ questions.
5. The chatbot returns the answer with the highest similarity when it meets the matching threshold.
6. If no suitable match is found, the chatbot displays a fallback response.

## 📌 Example Questions

- How can I track my order?
- What payment methods are accepted?
- What is your return policy?
- How can I get a refund?
- How long does delivery take?
- How can I cancel my order?

## 🎯 Project Objective

The objective of this project is to develop a simple and interactive FAQ chatbot that uses NLP techniques to understand user queries and provide relevant responses automatically.

## 👩‍💻 Developed By

**Simran Nikhath**

CodeAlpha AI Internship – Task 2

## 🔗 GitHub Repository

https://github.com/nikhathsimran-svg/CodeAlpha_FAQ_Chatbot
