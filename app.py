
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import os
import html
import sys
import requests
import sqlite3
import transformers
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NewsLens | AI News Platform",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM UI DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background-color: #101C35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Fix sidebar text input visibility */

[data-testid="stSidebar"] input {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    border: 1px solid #AAB8CC !important;
}

/* Placeholder text */
[data-testid="stSidebar"] input::placeholder {
    color: #718096 !important;
}

/* Input focus */
[data-testid="stSidebar"] input:focus {
    border: 2px solid #6C9CE0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 10px;
    border-radius: 8px;
}

h1, h2, h3 {
    color: #172B4D;
}

p {
    color: #46546A;
}

.news-card {
    background-color: #FFFFFF;
    border: 1px solid #E3E8F0;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.news-card h4 {
    color: #172B4D;
    font-size: 18px;
    margin-bottom: 10px;
}

.news-card p {
    color: #536176;
    line-height: 1.6;
}

.category-label {
    display: inline-block;
    background-color: #E8EEFF;
    color: #3156A3;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 10px;
}

.hero {
    background: linear-gradient(120deg, #142747, #294D7A);
    padding: 35px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
}

.hero p {
    color: #DCE7F7;
    font-size: 16px;
}

div.stButton > button {
    background-color: #244D82;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 8px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #17365F;
    color: white;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E3E8F0;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def clean_text(text):
    import re
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text



def render_news_card(article, category=None, score=None):

    import re
    import html

    # Decode repeatedly in case HTML is encoded more than once
    article = str(article)

    for _ in range(5):
        decoded = html.unescape(article)
        if decoded == article:
            break
        article = decoded

    # Remove HTML tags
    article = re.sub(r'<[^>]*>', ' ', article)

    # Remove extra whitespace
    article = re.sub(r'\s+', ' ', article).strip()

    # Display using native Streamlit components
    with st.container(border=True):

        if category:
            st.caption(f"📁 {category}")

        st.subheader(article[:115] + ("..." if len(article) > 115 else ""))

        st.write(article)

        if score is not None:
            st.caption(f"Similarity Score: {score:.3f}")


# ==================================================
# SQLITE DATABASE
# ==================================================

DB_PATH = "newslens.db"


def init_db():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # User profiles
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL
        )
    """)

    # Saved user interests
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_interests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            category TEXT NOT NULL,
            UNIQUE(username, category)
        )
    """)

    # Reading history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reading_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            article_title TEXT NOT NULL,
            category TEXT,
            source TEXT,
            article_url TEXT,
            read_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(username, article_title, article_url)
        )
    """)

    conn.commit()
    conn.close()


def register_user(username):

    conn = sqlite3.connect(DB_PATH)

    conn.execute(
        "INSERT OR IGNORE INTO users (username) VALUES (?)",
        (username,)
    )

    conn.commit()
    conn.close()


def save_interests(username, interests):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM user_interests WHERE username = ?",
        (username,)
    )

    for category in interests:

        cursor.execute("""
            INSERT OR IGNORE INTO user_interests
            (username, category)
            VALUES (?, ?)
        """, (username, category))

    conn.commit()
    conn.close()


def get_saved_interests(username):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT category
        FROM user_interests
        WHERE username = ?
    """, (username,))

    results = [row[0] for row in cursor.fetchall()]

    conn.close()

    return results


def save_reading(username, title, category="", source="", url=""):

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        INSERT OR IGNORE INTO reading_history
        (username, article_title, category, source, article_url)
        VALUES (?, ?, ?, ?, ?)
    """, (username, title, category, source, url))

    conn.commit()
    conn.close()


def get_reading_history(username):

    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query("""
        SELECT article_title, category, source, article_url, read_at
        FROM reading_history
        WHERE username = ?
        ORDER BY read_at DESC
    """, conn, params=(username,))

    conn.close()

    return df


def clear_reading_history(username):

    conn = sqlite3.connect(DB_PATH)

    conn.execute(
        "DELETE FROM reading_history WHERE username = ?",
        (username,)
    )

    conn.commit()
    conn.close()


# Create database and tables
init_db()


# ==================================================
# 4. LOAD DATA AND MODELS
# ==================================================

@st.cache_data
def load_data():

    news = pd.read_csv("data/news_dataset.csv")
    search_articles = pd.read_csv("data/search_articles.csv")
    embeddings = np.load("data/search_embeddings.npy")
    similar = pd.read_csv("models/similar_news_results.csv")

    return news, search_articles, embeddings, similar


@st.cache_resource
def load_classifier():
    print("PyTorch version:", torch.__version__)
    print("Transformers version:", transformers.__version__)
    print("CLOUD PYTHON VERSION:", sys.version)
    print("CLOUD PYTORCH VERSION:", torch.__version__)
    print("CLOUD TRANSFORMERS VERSION:", transformers.__version__)
    model_path = "models/logistic_regression.pkl"

    if not os.path.exists(model_path):
        model_path = "models/news_classifier.pkl"

    classifier = joblib.load(model_path)
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

    return classifier, vectorizer


@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_summarizer():

    model_name = "sshleifer/distilbart-cnn-12-6"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return tokenizer, model, device


# ==================================================
# LIVE NEWS API
# ==================================================

@st.cache_data(ttl=900)
def fetch_live_news(category, query):

    api_key = st.secrets["GNEWS_API_KEY"]

    if query.strip():

        url = "https://gnews.io/api/v4/search"

        params = {
            "q": query,
            "lang": "en",
            "country": "in",
            "max": 10,
            "apikey": api_key
        }

    else:

        url = "https://gnews.io/api/v4/top-headlines"

        params = {
            "category": category,
            "lang": "en",
            "country": "in",
            "max": 10,
            "apikey": api_key
        }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    if response.status_code != 200:
        raise Exception(
            f"News API error ({response.status_code}): "
            f"{response.text[:300]}"
        )

    data = response.json()

    return data.get("articles", [])



# Load project files

try:

    news_df, search_df, search_embeddings, similar_df = load_data()
    classifier, vectorizer = load_classifier()

except Exception as e:

    st.error(f"Error loading project files: {e}")
    st.stop()


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("# 📰 NewsLens")

    st.caption("AI-POWERED NEWS PLATFORM")

    st.divider()

    st.markdown("### 👤 User Profile")

    user_name = st.text_input(
        "Enter your name",
        value="Guest"
    ).strip()

    if not user_name:
        user_name = "Guest"

    register_user(user_name)

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Explore",
        [
            "Home",
            "Live News",
            "News Classification",
            "AI Summarization",
            "Similar News",
            "Personalized Recommendations",
            "Semantic Search",
            "Reading History"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### About NewsLens")

    st.caption(
        "An intelligent news platform powered by "
        "Machine Learning and Natural Language Processing."
    )

    st.divider()

    st.caption("NewsLens | Project Edition")
    st.caption("Built with Python and Streamlit")


# ==================================================
# 6. HOME PAGE
# ==================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to NewsLens 📰</h1>
        <p>
        Discover news, explore different topics and use
        Artificial Intelligence to understand information better.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.header("Explore the News")

    col1, col2 = st.columns([2, 1])

    with col1:

        search_query = st.text_input(
            "Search articles",
            placeholder="Search for technology, sports, business..."
        )

    with col2:

        categories = ["All"] + sorted(
            news_df["category"].dropna().unique().tolist()
        )

        selected_category = st.selectbox(
            "News Category",
            categories
        )

    display_df = news_df.copy()

    if selected_category != "All":

        display_df = display_df[
            display_df["category"] == selected_category
        ]

    if search_query.strip():

        display_df = display_df[
            display_df["text"].str.contains(
                search_query,
                case=False,
                na=False
            )
        ]

    st.divider()

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Available Articles", len(news_df))
    metric2.metric("Categories", news_df["category"].nunique())
    metric3.metric("Articles Found", len(display_df))

    st.subheader("News Articles")

    if display_df.empty:

        st.info("No articles found. Try another search.")

    else:
        for idx, (_, row) in enumerate(display_df.head(30).iterrows()):

            render_news_card(
                row["text"],
                category=row["category"]
            )

            if st.button("📖 Mark as Read", key=f"home_read_{idx}"):

                save_reading(
                    user_name,
                    str(row["text"]),
                    str(row["category"]),
                    "AG News Dataset",
                    ""
                )

                st.success("Article saved to your reading history!")

# ==================================================
# LIVE NEWS PAGE
# ==================================================

elif page == "Live News":

    st.title("🌍 Live News")

    st.write(
        "Explore news headlines from different categories "
        "and discover stories from news sources in India."
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        category_options = {
            "General": "general",
            "World": "world",
            "India": "nation",
            "Business": "business",
            "Technology": "technology",
            "Entertainment": "entertainment",
            "Sports": "sports",
            "Science": "science",
            "Health": "health"
        }

        selected_category = st.selectbox(
            "Choose a news category",
            list(category_options.keys())
        )

    with col2:

        st.write("")
        st.write("")

        refresh = st.button(
            "🔄 Refresh News",
            use_container_width=True
        )

    search_query = st.text_input(
        "Search for a news topic (optional)",
        placeholder="Example: Artificial Intelligence in India"
    )

    st.caption(
        "Leave the search box empty to view category headlines."
    )

    if "live_news_loaded" not in st.session_state:
        st.session_state.live_news_loaded = False

    if st.button("Get News", type="primary") or refresh:

        st.session_state.live_news_loaded = True

        # Clear cached data to fetch fresh results on refresh
        if refresh:
            fetch_live_news.clear()

    if st.session_state.live_news_loaded:

        try:

            with st.spinner("Fetching news articles..."):

                articles = fetch_live_news(
                    category_options[selected_category],
                    search_query
                )

            st.divider()

            st.subheader(
                f"{'Search Results' if search_query.strip() else selected_category + ' Headlines'}"
            )

            if not articles:

                st.info("No articles found. Try another category or search.")

            else:

                st.success(
                    f"Found {len(articles)} news articles."
                )

                for idx, article in enumerate(articles):

                    with st.container(border=True):

                        st.subheader(
                            article.get("title", "No title available")
                        )

                        image_url = article.get("image")

                        if image_url:
                            try:
                                st.image(image_url, width=400)
                            except Exception:
                                pass

                        description = article.get("description")

                        if description:
                            st.write(description)

                        source = article.get("source", {})
                        source_name = source.get("name", "Unknown source")

                        published = article.get(
                            "publishedAt",
                            "Date unavailable"
                        )

                        st.caption(
                            f"Source: {source_name} | Published: {published}"
                        )

                        article_url = article.get("url")

                        if article_url:
                            st.link_button(
                                "Read Full Article ↗",
                                article_url
                            )
                        if st.button(
                            "📖 Mark as Read",
                            key=f"live_read_{idx}"
                        ):

                            save_reading(
                                user_name,
                                article.get("title", ""),
                                selected_category,
                                source_name,
                                article_url or ""
                            )

                            st.success(
                                "Article saved to your reading history!"
                            )

        except KeyError:

            st.error(
                "API key not found. Please check "
                ".streamlit/secrets.toml."
            )

        except requests.exceptions.RequestException as e:

            st.error(f"Could not connect to the news service: {e}")

        except Exception as e:

            st.error(f"Unable to fetch news: {e}")


# ==================================================
# 7. NEWS CLASSIFICATION
# ==================================================

elif page == "News Classification":

    st.title("🤖 News Classification")

    st.write(
        "Automatically identify the category of a news article "
        "using a trained Machine Learning model."
    )

    st.info(
        "Enter a news article below. The model will classify it "
        "into World, Sports, Business or Sci/Tech."
    )

    article = st.text_area(
        "Enter your news article",
        height=200,
        placeholder="Paste your news article here..."
    )

    if st.button("Predict Category"):

        if article.strip():

            article_vector = vectorizer.transform(
                [clean_text(article)]
            )

            prediction = classifier.predict(article_vector)[0]

            category_names = {
                0: "World",
                1: "Sports",
                2: "Business",
                3: "Sci/Tech"
            }

            predicted_category = category_names.get(
                prediction,
                str(prediction)
            )

            st.divider()

            st.subheader("Classification Result")

            st.success(f"Predicted Category: {predicted_category}")

            if hasattr(classifier, "predict_proba"):

                probabilities = classifier.predict_proba(
                    article_vector
                )[0]

                st.subheader("Prediction Confidence")

                for index, probability in enumerate(probabilities):

                    name = category_names.get(index, str(index))

                    st.write(f"**{name}** — {probability:.2%}")

                    st.progress(float(probability))

        else:

            st.warning("Please enter a news article.")


# ==================================================
# 8. AI SUMMARIZATION
# ==================================================

elif page == "AI Summarization":

    st.title("✍️ AI News Summarization")

    st.write(
        "Convert lengthy news articles into short and "
        "meaningful summaries using an NLP model."
    )

    article = st.text_area(
        "Paste your news article",
        height=220,
        placeholder="Paste a long news article here..."
    )

    if st.button("Generate Summary"):

        if article.strip():

            with st.spinner("AI is generating your summary..."):

                try:

                    tokenizer, model, device = load_summarizer()

                    inputs = tokenizer(
                        article,
                        return_tensors="pt",
                        max_length=1024,
                        truncation=True
                    ).to(device)

                    summary_ids = model.generate(
                        inputs["input_ids"],
                        max_length=100,
                        min_length=20,
                        num_beams=4,
                        early_stopping=True
                    )

                    summary = tokenizer.decode(
                        summary_ids[0],
                        skip_special_tokens=True
                    )

                    st.divider()

                    st.subheader("Generated Summary")

                    with st.container(border=True):

                        st.write(summary)

                    st.success("Summary generated successfully!")

                except Exception as e:

                    st.error(f"Summarization error: {e}")

        else:

            st.warning("Please enter an article.")


# ==================================================
# 9. SIMILAR NEWS
# ==================================================

elif page == "Similar News":

    st.title("🔎 Similar News Detection")

    st.write(
        "Find articles that discuss similar topics or have "
        "similar meanings using Sentence Transformers."
    )

    article_options = news_df["text"].dropna().tolist()

    selected_article = st.selectbox(
        "Choose a news article",
        article_options
    )

    if st.button("Find Similar News"):

        with st.spinner("Finding related articles..."):

            embedding_model = load_embedding_model()

            query_embedding = embedding_model.encode(
                [selected_article]
            )

            scores = cosine_similarity(
                query_embedding,
                search_embeddings
            )[0]

            top_indices = scores.argsort()[-10:][::-1]

            st.divider()

            st.subheader("Related News Articles")

            count = 0

            for idx in top_indices:

                candidate = search_df.iloc[idx]["text"]

                if candidate.strip() == selected_article.strip():
                    continue

                render_news_card(
                    candidate,
                    score=float(scores[idx])
                )

                count += 1

                if count == 5:
                    break


# ==================================================
# 10. PERSONALIZED RECOMMENDATIONS
# ==================================================

elif page == "Personalized Recommendations":

    st.title("❤️ Personalized Recommendations")

    st.write(
        "Select your favourite news categories to receive "
        "recommendations based on your interests."
    )


    saved_interests = get_saved_interests(user_name)

    default_interests = (
        saved_interests
        if saved_interests
        else ["Business", "Sci/Tech"]
    )

    interests = st.multiselect(
        "What are you interested in?",
        ["World", "Sports", "Business", "Sci/Tech"],
        default=default_interests
    )

    if st.button("💾 Save My Interests"):

        save_interests(user_name, interests)

        st.success("Your interests have been saved!")


    if st.button("Get Recommendations"):

        if interests:

            category_names = {
                "World": 0,
                "Sports": 1,
                "Business": 2,
                "Sci/Tech": 3
            }

            selected_labels = [
                category_names[x] for x in interests
            ]

            filtered_df = news_df[
                news_df["label"].isin(selected_labels)
            ].copy()

            if not filtered_df.empty:

                user_profile = " ".join(interests)

                user_vector = vectorizer.transform(
                    [clean_text(user_profile)]
                )

                article_vectors = vectorizer.transform(
                    filtered_df["clean_text"].fillna("")
                )

                scores = cosine_similarity(
                    user_vector,
                    article_vectors
                ).flatten()

                top_indices = scores.argsort()[-10:][::-1]

                st.divider()

                st.subheader("Recommended For You")

                for idx in top_indices[::-1]:

                    row = filtered_df.iloc[idx]

                    render_news_card(
                        row["text"],
                        category=row["category"],
                        score=float(scores[idx])
                    )

            else:

                st.info("No articles found for these interests.")

        else:

            st.warning("Please select at least one interest.")


# ==================================================
# 11. SEMANTIC SEARCH
# ==================================================

elif page == "Semantic Search":

    st.title("🔍 Semantic News Search")

    st.write(
        "Search news using natural language. The system "
        "retrieves articles based on meaning rather than "
        "only exact keyword matching."
    )

    query = st.text_input(
        "What news are you looking for?",
        placeholder="Example: Artificial intelligence developments"
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Search News"):

        if query.strip():

            with st.spinner("Searching for relevant articles..."):

                embedding_model = load_embedding_model()

                query_embedding = embedding_model.encode([query])

                scores = cosine_similarity(
                    query_embedding,
                    search_embeddings
                )[0]

                top_indices = scores.argsort()[-top_k:][::-1]

                st.divider()

                st.subheader("Search Results")

                for idx in top_indices:

                    render_news_card(
                        search_df.iloc[idx]["text"],
                        score=float(scores[idx])
                    )

        else:

            st.warning("Please enter a search query.")



# ==================================================
# READING HISTORY
# ==================================================

elif page == "Reading History":

    st.title("📚 My Reading History")

    st.write(
        f"Articles saved by user: **{user_name}**"
    )

    history_df = get_reading_history(user_name)

    if history_df.empty:

        st.info(
            "You haven't saved any articles yet. "
            "Visit Home or Live News and click Mark as Read."
        )

    else:

        st.metric(
            "Articles Read",
            len(history_df)
        )

        st.divider()

        for idx, row in history_df.iterrows():

            with st.container(border=True):

                st.subheader(row["article_title"])

                st.caption(
                    f"Category: {row['category']} | "
                    f"Source: {row['source']}"
                )

                st.caption(
                    f"Read on: {row['read_at']}"
                )

                if row["article_url"]:

                    st.link_button(
                        "Open Original Article ↗",
                        row["article_url"]
                    )

        st.divider()

        if st.button("🗑️ Clear Reading History"):

            clear_reading_history(user_name)

            st.success("Reading history cleared!")

            st.rerun()


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <p><b>📰 NewsLens</b></p>
        <p>AI-Powered Personalized News Aggregator</p>
        <p style="font-size:12px;">
        Powered by Machine Learning, NLP and Streamlit
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
