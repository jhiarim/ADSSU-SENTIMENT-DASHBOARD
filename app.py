
import streamlit as st
import pandas as pd
import re
import plotly.express as px
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ADSSU Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("ADSSU Student Satisfaction Dashboard")
st.caption("Data Mining-Based Sentiment Analysis")

# ==========================================
# 2. STOPWORDS
# ==========================================

stop_words = {
    "the", "and", "is", "are", "was", "were",
    "to", "of", "in", "for", "with", "on",
    "at", "this", "that", "it", "be", "as",
    "a", "an", "i", "we", "they", "you",
    "my", "our", "very", "more", "most",
    "some", "because", "but", "have", "has",
    "kay", "ang", "sa", "nga", "ug", "og",
    "mga", "ako", "ko", "kami", "namo",
    "nila", "niya", "ra", "lang", "unta",
    "man", "dili", "wala", "naa", "na",
    "pa", "po", "kaayo", "gyud"
}

# ==========================================
# 3. DATA CLEANING FUNCTION
# ==========================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove unnecessary symbols and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization and stopword removal
    words = [
        word for word in text.split()
        if len(word) > 2 and word not in stop_words
    ]

    return " ".join(words)


# ==========================================
# 4. DATASET UPLOAD
# ==========================================

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin1")

        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # ==========================================
        # 5. INITIAL DATA CLEANING
        # ==========================================

        original_rows = len(df)

        df = df.dropna(how="all")
        df = df.drop_duplicates()

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Records", original_rows)
        col2.metric("Clean Records", len(df))
        col3.metric("Removed Records", original_rows - len(df))

        st.dataframe(df.head(10), use_container_width=True)

        # ==========================================
        # 6. SELECT FEEDBACK COLUMN
        # ==========================================

        st.subheader("Select Feedback Column")

        text_columns = [
            col for col in df.columns
            if df[col].dtype == "object"
        ]

        if not text_columns:
            st.error("No text columns found in the dataset.")
            st.stop()

        suggested_names = [
            "feedback", "comment", "response",
            "student feedback", "remarks", "text"
        ]

        default_column = next(
            (
                col for col in text_columns
                if col.lower() in suggested_names
            ),
            text_columns[0]
        )

        feedback_column = st.selectbox(
            "Choose the student feedback column:",
            text_columns,
            index=text_columns.index(default_column)
        )

        # ==========================================
        # 7. TEXT PREPROCESSING
        # ==========================================

        df["Cleaned Feedback"] = (
            df[feedback_column].apply(clean_text)
        )

        # Remove empty feedback after cleaning
        df = df[df["Cleaned Feedback"] != ""].copy()

        st.subheader("Text Preprocessing Results")

        st.dataframe(
            df[[feedback_column, "Cleaned Feedback"]].head(15),
            use_container_width=True
        )

        # ==========================================
        # 8. WORD FREQUENCY
        # ==========================================

        st.subheader("Frequently Mentioned Words")

        all_words = " ".join(
            df["Cleaned Feedback"]
        ).split()

        word_counts = Counter(all_words).most_common(15)

        word_df = pd.DataFrame(
            word_counts,
            columns=["Word", "Frequency"]
        )

        if not word_df.empty:

            fig = px.bar(
                word_df.sort_values("Frequency"),
                x="Frequency",
                y="Word",
                orientation="h",
                title="Top 15 Frequently Mentioned Words"
            )

            st.plotly_chart(fig, use_container_width=True)

        # ==========================================
        # 9. NAIVE BAYES SENTIMENT ANALYSIS
        # ==========================================

        st.subheader("Naïve Bayes Sentiment Analysis")

        st.info(
            "Select an existing sentiment label column "
            "to train and evaluate the Naïve Bayes classifier."
        )

        label_columns = [
            col for col in df.columns
            if col != feedback_column
            and col != "Cleaned Feedback"
        ]

        label_options = ["-- None --"] + label_columns

        label_column = st.selectbox(
            "Select existing sentiment label:",
            label_options
        )

        if label_column != "-- None --":

            model_data = df[
                ["Cleaned Feedback", label_column]
            ].dropna().copy()

            X = model_data["Cleaned Feedback"]
            y = model_data[label_column].astype(str).str.strip().str.lower()

            valid = y != ""

            X = X[valid]
            y = y[valid]

            class_counts = y.value_counts()

            if len(class_counts) < 2 or class_counts.min() < 2:

                st.warning(
                    "At least two sentiment classes are needed, "
                    "with at least two records per class."
                )

            else:

                model = Pipeline([
                    ("tfidf", TfidfVectorizer()),
                    ("classifier", MultinomialNB())
                ])

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.20,
                    random_state=42,
                    stratify=y
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                st.metric(
                    "Model Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

                # Predict all cleaned feedback
                df["Predicted Sentiment"] = model.predict(
                    df["Cleaned Feedback"]
                )

                st.success("Sentiment analysis completed!")

                # ==========================================
                # 10. SENTIMENT DISTRIBUTION
                # ==========================================

                sentiment_counts = (
                    df["Predicted Sentiment"]
                    .value_counts()
                    .reset_index()
                )

                sentiment_counts.columns = [
                    "Sentiment", "Frequency"
                ]

                fig = px.pie(
                    sentiment_counts,
                    names="Sentiment",
                    values="Frequency",
                    title="Student Sentiment Distribution",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Sentiment Classification Results")

                st.dataframe(
                    df[
                        [
                            feedback_column,
                            "Cleaned Feedback",
                            "Predicted Sentiment"
                        ]
                    ],
                    use_container_width=True
                )

                st.subheader("Classification Report")

                report = classification_report(
                    y_test,
                    predictions,
                    output_dict=True,
                    zero_division=0
                )

                st.dataframe(
                    pd.DataFrame(report).transpose(),
                    use_container_width=True
                )

        else:

            st.warning(
                "No sentiment label selected. "
                "Data cleaning and word frequency are available, "
                "but Naïve Bayes training requires labeled data."
            )

        # ==========================================
        # 11. DOWNLOAD CLEANED DATASET
        # ==========================================

        st.subheader("Download Results")

        csv_data = df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="Download Cleaned Dataset",
            data=csv_data,
            file_name="ADSSU_Cleaned_Dataset.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"An error occurred: {e}")

else:

    st.info(
        "Please upload your student satisfaction dataset "
        "using the sidebar to view the dashboard."
    )

    st.markdown("""
    ### Dashboard Features

    - Dataset Upload
    - Data Cleaning
    - Text Preprocessing
    - Word Frequency Analysis
    - TF-IDF Feature Extraction
    - Naïve Bayes Classification
    - Sentiment Distribution
    - Model Accuracy
    - Download Cleaned Dataset
    """)
