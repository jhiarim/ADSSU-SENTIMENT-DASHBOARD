
import io
import re
import os
import pandas as pd
import plotly.express as px
import streamlit as st

from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans


st.set_page_config(
    page_title="ADSSU Student Satisfaction Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.main-header {
    font-size:2.25rem;
    font-weight:800;
    color:#1f8a5b;
    text-align:center;
    padding:.5rem 0
}
.sub-header {
    text-align:center;
    opacity:.75;
    margin-bottom:1.2rem
}
.metric-card {
    background:linear-gradient(135deg,#1f8a5b,#1f4e79);
    color:white;
    padding:1rem;
    border-radius:12px;
    text-align:center
}
.metric-card h2 {
    color:white;
    margin:0
}
</style>
<div class="main-header">🎓 ADSSU Student Satisfaction Dashboard</div>
<div class="sub-header">
Data Mining-Based Sentiment Analysis of Student Satisfaction on the Quality of Services and Facilities
</div>
""", unsafe_allow_html=True)


SERVICES = [
    "Enrollment / Registrar", "Library Services", "IT Services",
    "Guidance Services", "Student Affairs", "Scholarship Services",
    "Campus Safety and Security", "Clinic Services"
]

FACILITIES = [
    "Computer Laboratories", "Classrooms", "Library Facilities",
    "Internet / Wi-Fi", "Study Areas", "Comfort Rooms"
]

CATEGORIES = SERVICES + FACILITIES
SENTIMENTS = ["positive", "neutral", "negative"]

LIKERT = {
    "very satisfied": 5,
    "satisfied": 4,
    "neutral": 3,
    "dissatisfied": 2,
    "very dissatisfied": 1,
    "strongly agree": 5,
    "agree": 4,
    "moderately agree": 3,
    "disagree": 2,
    "strongly disagree": 1
}

STOPWORDS = set("""
the and is are was were to of in for with on at this that it be as a an
i we they you my our very some because but have has so also po kay ang sa
nga ug og mga ako ko kami namo nila niya ra lang unta man naa na pa
kaayo gyud
""".split())

POSITIVE = set("""
good great nice excellent helpful clean fast comfortable satisfied happy
love best friendly accessible organized efficient safe convenient
approachable thank thanks maayo nindot limpyo paspas tarong okay ganahan
salamat hapsay buotan stable kusog enough
""".split())

NEGATIVE = set("""
bad poor slow dirty hot broken lack lacking insufficient noisy crowded
late delay delayed rude unsafe difficult hard problem issue worst
uncomfortable limited damaged smelly improve need needs hinay hugaw init
guba kulang saba dugay lisod baho pangit samok bagal sira mainit unstable
weak layo kapoy wala walay
""".split())

NEGATORS = {
    "not", "no", "dili", "wala", "walay", "never",
    "di", "hindi", "isnt", "aren't"
}

NO_ANSWER = {
    "", "none", "wala", "wala man", "wala ra",
    "no comment", "no comments", "n a", "nothing", "no"
}

TOPICS = {
    "Enrollment / Registrar": r"enrol|registrar|registration|records|tor|grades",
    "Library Services": r"library|librarian|libro|books?",
    "IT Services": r"it services?|portal|system|technician|ict|lms",
    "Guidance Services": r"guidance|counsel",
    "Student Affairs": r"student affairs|osas|organizations?|activities|student council",
    "Scholarship Services": r"scholar|allowance|tes|tulong dunong",
    "Campus Safety and Security": r"guards?|security|safety|safe|gate",
    "Clinic Services": r"clinic|nurse|medicine|medical|tambal|health",
    "Computer Laboratories": r"computers?|com\s?lab|laboratory|keyboard|mouse|ict lab",
    "Classrooms": r"classrooms?|rooms?(?! comfort)|chairs?|lingkuranan|electric ?fan|aircon|projector",
    "Library Facilities": r"library|books?|seating|shelf",
    "Internet / Wi-Fi": r"internet|internent|wi[\s-]?fi|wifi|signal|connection|network",
    "Study Areas": r"study area|kiosk|benches|tambayan|study shed|tambay",
    "Comfort Rooms": r"comfort rooms?|\bcr\b|toilet|restroom|banyo|kasilyas|tubig|water"
}

OPEN_ENDED_HINTS = [
    "positive",
    "negative experiences",
    "overall experience",
    "needs the most improvement",
    "recommend"
]


def clean_text(value):
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"wi[\s-]?fi", "wifi", text)
    text = text.replace("internent", "internet")

    words = re.sub(r"[^a-zñ\s]", " ", text).split()

    return " ".join(
        w for w in words
        if len(w) > 1 and w not in STOPWORDS
    )


def rule_label(value):
    words = re.findall(r"[a-zñ]+", str(value).lower())

    if " ".join(words) in NO_ANSWER:
        return "neutral"

    score = 0

    for i, word in enumerate(words):
        negated = any(
            w in NEGATORS
            for w in words[max(0, i - 3):i]
        )

        if word in POSITIVE:
            score += -1 if negated else 1

        elif word in NEGATIVE:
            score += 1 if negated else -1

    if score > 0:
        return "positive"
    elif score < 0:
        return "negative"

    return "neutral"


def to_score(series):
    text = series.astype(str).str.strip().str.lower()
    numeric = pd.to_numeric(series, errors="coerce")

    mapped = text.map(LIKERT).fillna(numeric)

    return mapped.where(mapped.isin([1, 2, 3, 4, 5]))


def interpretation(mean):
    if mean >= 4.51:
        return "Very Satisfied"
    if mean >= 3.51:
        return "Satisfied"
    if mean >= 2.51:
        return "Neutral"
    if mean >= 1.51:
        return "Dissatisfied"

    return "Very Dissatisfied"


def find_column(columns, terms):
    return next(
        (
            c for c in columns
            if any(term in str(c).lower() for term in terms)
        ),
        None
    )


def evaluate_sentiment_models(responses, human_labels=None):

    if human_labels is not None:
        train = human_labels.copy()
        train["cleaned"] = train["response"].apply(clean_text)
        train["sentiment"] = (
            train["sentiment"].astype(str).str.strip().str.lower()
        )

        train = train[
            train["sentiment"].isin(SENTIMENTS)
            & (train["cleaned"] != "")
        ]

        train = train.drop_duplicates("cleaned")
        label_source = "Human-labeled"

    else:
        train = responses[["response", "cleaned"]].copy()
        train["sentiment"] = train["response"].apply(rule_label)
        train = train.drop_duplicates("cleaned")
        label_source = "Automatically generated (weak labels)"

    valid = (
        len(train) >= 30
        and train["sentiment"].nunique() == 3
        and train["sentiment"].value_counts().min() >= 3
    )

    if not valid:
        return {}, train, False, label_source

    Xtr, Xte, ytr, yte = train_test_split(
        train["cleaned"],
        train["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=train["sentiment"]
    )

    algorithms = {
        "Naïve Bayes": MultinomialNB(),
        "Support Vector Machine (SVM)": LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    }

    results = {}

    for name, classifier in algorithms.items():

        pipeline = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1
            ),
            classifier
        )

        pipeline.fit(Xtr, ytr)
        predicted = pipeline.predict(Xte)

        precision, recall, f1, _ = precision_recall_fscore_support(
            yte,
            predicted,
            average="weighted",
            zero_division=0
        )

        results[name] = {
            "model": pipeline,
            "metrics": {
                "Accuracy": accuracy_score(yte, predicted),
                "Precision": precision,
                "Recall": recall,
                "F1-Score": f1
            },
            "confusion_matrix": confusion_matrix(
                yte,
                predicted,
                labels=SENTIMENTS
            )
        }

    return results, train, True, label_source


# =====================================================
# DATASET UPLOAD
# =====================================================

uploaded = st.file_uploader(
    "Upload the student satisfaction dataset (Excel or CSV)",
    type=["xlsx", "csv"],
    help="Choose an Excel or CSV file."
)

if uploaded is None:
    st.info(
        "Upload your survey file to open the dashboard. "
        "The uploaded file is not permanently saved by this app."
    )
    st.stop()

file_bytes = uploaded.getvalue()
extension = os.path.splitext(uploaded.name)[1].lower()

if extension == ".xlsx":

    sheets = pd.read_excel(
        io.BytesIO(file_bytes),
        sheet_name=None
    )

    raw = next(
        (
            v for k, v in sheets.items()
            if k.strip().lower() != "labeled"
        ),
        next(iter(sheets.values()))
    )

    labeled_sheet = next(
        (
            v for k, v in sheets.items()
            if k.strip().lower() == "labeled"
        ),
        None
    )

else:
    raw = pd.read_csv(
        io.BytesIO(file_bytes),
        encoding="utf-8-sig"
    )

    labeled_sheet = None

raw.columns = [str(c).strip() for c in raw.columns]

df = (
    raw.dropna(how="all")
    .drop_duplicates()
    .reset_index(drop=True)
)

cols = list(df.columns)

course_col = find_column(cols, ["course"])
year_col = find_column(cols, ["year level", "year:"])

text_guess = [
    c for c in cols
    if any(h in c.lower() for h in OPEN_ENDED_HINTS)
]

if not text_guess:
    text_guess = [
        c for c in cols
        if pd.api.types.is_string_dtype(df[c])
        and not re.search(
            r"timestamp|email|name|consent|course|year",
            c.lower()
        )
        and df[c].dropna().astype(str).str.split().str.len().mean() > 2
    ]

likert_guess = [
    c for c in cols
    if to_score(df[c]).notna().mean() > .75
    and c not in text_guess
]


# =====================================================
# COLUMN SETTINGS
# =====================================================

with st.sidebar.expander("Column settings", expanded=False):

    text_cols = st.multiselect(
        "Open-ended response columns",
        cols,
        default=text_guess
    )

    likert_cols = st.multiselect(
        "Likert rating columns",
        cols,
        default=likert_guess
    )

    demographic_options = ["-- None --"] + cols

    default_course = (
        demographic_options.index(course_col)
        if course_col in demographic_options else 0
    )

    default_year = (
        demographic_options.index(year_col)
        if year_col in demographic_options else 0
    )

    course_pick = st.selectbox(
        "Course column",
        demographic_options,
        index=default_course
    )

    year_pick = st.selectbox(
        "Year level column",
        demographic_options,
        index=default_year
    )


groups = {}

if course_pick != "-- None --":
    groups["Course"] = course_pick

if year_pick != "-- None --":
    groups["Year Level"] = year_pick


st.sidebar.header("Filters")

view = df.copy()

for label, col in groups.items():

    selected = st.sidebar.multiselect(
        f"Filter by {label}",
        sorted(view[col].dropna().astype(str).unique())
    )

    if selected:
        view = view[
            view[col].astype(str).isin(selected)
        ]

if view.empty:
    st.warning("No respondents match the selected filters.")
    st.stop()


# =====================================================
# OPEN-ENDED RESPONSES
# =====================================================

responses = pd.DataFrame(
    columns=["question", "response", "cleaned"]
)

if text_cols:

    responses = view[text_cols].melt(
        var_name="question",
        value_name="response"
    ).dropna()

    responses["response"] = (
        responses["response"].astype(str).str.strip()
    )

    responses = responses[
        responses["response"] != ""
    ]

    responses["cleaned"] = (
        responses["response"].apply(clean_text)
    )

    responses = responses[
        responses["cleaned"] != ""
    ].reset_index(drop=True)


# =====================================================
# HUMAN-LABELED DATA
# =====================================================

human_labels = None

if labeled_sheet is not None:

    labeled_sheet.columns = [
        str(c).strip().lower()
        for c in labeled_sheet.columns
    ]

    if {"response", "sentiment"}.issubset(labeled_sheet.columns):

        human_labels = labeled_sheet[
            ["response", "sentiment"]
        ].dropna()


# =====================================================
# SENTIMENT MODEL TRAINING
# =====================================================

model_results = {}
train_data = pd.DataFrame()
model_ok = False
label_source = "Not available"

if not responses.empty:

    model_results, train_data, model_ok, label_source = (
        evaluate_sentiment_models(
            responses,
            human_labels
        )
    )

    if model_ok:

        responses["sentiment"] = (
            model_results["Naïve Bayes"]["model"].predict(
                responses["cleaned"]
            )
        )

metrics = (
    model_results.get("Naïve Bayes", {}).get("metrics")
)


# =====================================================
# SATISFACTION ANALYSIS
# =====================================================

ranking = None
weighted_mean = None
item_means = pd.DataFrame()

if likert_cols:

    score_data = view[likert_cols].apply(to_score)
    all_scores = score_data.stack().dropna()

    if not all_scores.empty:

        weighted_mean = all_scores.mean()

        def category_for_question(question):

            q = str(question).lower()

            rules = [
                ("Enrollment / Registrar", ["enrollment", "registrar"]),
                ("Library Services", ["library services"]),
                ("IT Services", ["it services", "wi-fi, lms"]),
                ("Guidance Services", ["guidance services"]),
                ("Student Affairs", ["student affairs"]),
                ("Scholarship Services", ["scholarship services"]),
                ("Campus Safety and Security", ["campus safety"]),
                ("Clinic Services", ["clinic services"]),
                ("Computer Laboratories", ["computer laboratories"]),
                ("Classrooms", ["classrooms"]),
                ("Library Facilities", ["library facilities"]),
                ("Internet / Wi-Fi", ["internet / wi-fi"]),
                ("Study Areas", ["study areas"]),
                ("Comfort Rooms", ["comfort rooms"])
            ]

            return next(
                (
                    cat for cat, keys in rules
                    if any(k in q for k in keys)
                ),
                "Uncategorized"
            )

        item_map = pd.DataFrame({
            "Item": likert_cols,
            "Category": [
                category_for_question(c)
                for c in likert_cols
            ]
        })

        with st.sidebar.expander(
            "Check Likert item categories",
            expanded=False
        ):

            item_map = st.data_editor(
                item_map,
                hide_index=True,
                column_config={
                    "Category": st.column_config.SelectboxColumn(
                        options=CATEGORIES + ["Uncategorized"]
                    )
                },
                disabled=["Item"],
                key="category_editor"
            )

        rows = []

        for cat, part in item_map.groupby(
            "Category",
            sort=False
        ):

            item_names = part["Item"].tolist()
            vals = score_data[item_names].stack().dropna()

            if len(vals):

                rows.append({
                    "Category": cat,
                    "Type": (
                        "Service" if cat in SERVICES
                        else "Facility"
                    ),
                    "Weighted Mean": vals.mean(),
                    "% Satisfied": (vals >= 4).mean() * 100,
                    "% Not Dissatisfied": (vals > 2).mean() * 100,
                    "Interpretation": interpretation(vals.mean())
                })

        ranking = pd.DataFrame(rows)

        item_means = (
            score_data.mean()
            .rename_axis("Item")
            .reset_index(name="Weighted Mean")
        )

        item_means = item_means.sort_values(
            "Weighted Mean",
            ascending=False
        )


# =====================================================
# DASHBOARD TABS
# =====================================================

t_overview, t_sentiment, t_keywords, t_patterns, t_satisfaction, t_recommend = st.tabs([
    "📊 Overview",
    "1️⃣ Sentiment & Model Evaluation",
    "2️⃣ Keywords (TF-IDF)",
    "3️⃣ Patterns & Trends",
    "4️⃣ Satisfaction & SAW Ranking",
    "💡 Recommendations / Export"
])


# =====================================================
# OVERVIEW
# =====================================================

with t_overview:

    st.subheader("Dashboard Overview")

    cards = [
        ("Respondents", f"{len(view):,}"),
        ("Open-ended Comments", f"{len(responses):,}"),
        (
            "Overall Weighted Mean",
            "—" if weighted_mean is None
            else f"{weighted_mean:.2f}/5"
        ),
        (
            "Naïve Bayes Accuracy",
            "—" if metrics is None
            else f"{metrics['Accuracy']*100:.2f}%"
        )
    ]

    for col, (label, value) in zip(
        st.columns(4),
        cards
    ):

        col.markdown(
            f'<div class="metric-card">{label}<h2>{value}</h2></div>',
            unsafe_allow_html=True
        )

    st.subheader("Demographic Profile of Respondents")

    if not groups:

        st.info(
            "Select the Course and/or Year Level columns "
            "in Column settings."
        )

    else:

        chart_cols = st.columns(len(groups))

        for chart_col, (label, col) in zip(
            chart_cols,
            groups.items()
        ):

            counts = (
                view[col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .rename_axis(label)
                .reset_index(name="Respondents")
            )

            chart_col.plotly_chart(
                px.pie(
                    counts,
                    names=label,
                    values="Respondents",
                    hole=.42,
                    title=f"Respondents by {label}"
                ),
                use_container_width=True
            )

            chart_col.caption(f"{label} distribution")

    left, right = st.columns(2)

    if "sentiment" in responses.columns:

        sentiment_counts = (
            responses["sentiment"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
            .rename_axis("Sentiment")
            .reset_index(name="Responses")
        )

        left.plotly_chart(
            px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Responses",
                hole=.4,
                title="Overall Sentiment Distribution"
            ),
            use_container_width=True
        )

    if ranking is not None and not ranking.empty:

        right.plotly_chart(
            px.bar(
                ranking,
                x="Category",
                y="Weighted Mean",
                color="Type",
                title="Average Satisfaction by Service and Facility",
                text_auto=".2f"
            ),
            use_container_width=True
        )

    if not responses.empty:

        st.subheader("Most common open-ended response topics")

        topic_counts = []
        lower_comments = responses["response"].str.lower()

        for cat, pattern in TOPICS.items():

            count = int(
                lower_comments.str.contains(
                    pattern,
                    regex=True,
                    na=False
                ).sum()
            )

            topic_counts.append({
                "Service / Facility": cat,
                "Mentioned Comments": count
            })

        topic_df = pd.DataFrame(
            topic_counts
        ).sort_values(
            "Mentioned Comments",
            ascending=False
        )

        st.plotly_chart(
            px.bar(
                topic_df,
                x="Mentioned Comments",
                y="Service / Facility",
                orientation="h",
                title="Comments mentioning each service or facility"
            ),
            use_container_width=True
        )


# =====================================================
# SENTIMENT AND MODEL EVALUATION
# =====================================================

with t_sentiment:

    st.subheader(
        "Objective 1: Classify student feedback into positive, negative, "
        "and neutral sentiments using Naïve Bayes, SVM, and Logistic "
        "Regression, and compare their performance using Accuracy, "
        "Precision, Recall, and F1-Score"
    )

    if responses.empty:

        st.warning(
            "Choose the open-ended response columns in Column settings."
        )

    elif not model_ok:

        st.error(
            "Not enough labeled comments to evaluate the three classifiers. "
            "For a three-class evaluation, provide at least 30 labeled "
            "comments with positive, neutral, and negative examples "
            "(at least 3 per class)."
        )

    else:

        if human_labels is None:

            st.warning(
                "Weak-label mode: scores are measured against labels "
                "generated by word-list rules, not verified human judgments. "
                "For a defensible research evaluation, manually label a "
                "representative set of comments in an Excel sheet named "
                "'labeled' with columns response and sentiment."
            )

        else:

            st.success(
                f"Evaluation uses {len(train_data)} manually labeled "
                f"comments. Label source: {label_source}."
            )

        st.markdown("### Individual Model Evaluation")

        for algorithm_name, result in model_results.items():

            with st.expander(
                algorithm_name,
                expanded=True
            ):

                metric_cols = st.columns(4)

                for col, metric_name in zip(
                    metric_cols,
                    ["Accuracy", "Precision", "Recall", "F1-Score"]
                ):

                    col.metric(
                        metric_name,
                        f"{result['metrics'][metric_name]*100:.2f}%"
                    )

                cm_df = pd.DataFrame(
                    result["confusion_matrix"],
                    index=[
                        f"Actual {s}"
                        for s in SENTIMENTS
                    ],
                    columns=[
                        f"Predicted {s}"
                        for s in SENTIMENTS
                    ]
                )

                st.plotly_chart(
                    px.imshow(
                        cm_df,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Blues",
                        title=f"Confusion Matrix — {algorithm_name}"
                    ),
                    use_container_width=True
                )

        comparison = pd.DataFrame([
            {"Algorithm": name, **result["metrics"]}
            for name, result in model_results.items()
        ])

        st.markdown("### Model Performance Comparison")

        st.dataframe(
            comparison.style.format({
                c: "{:.2%}"
                for c in [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-Score"
                ]
            }),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Sentiment of ALL open-ended responses")

        counts = (
            responses["sentiment"]
            .value_counts()
            .reindex(SENTIMENTS, fill_value=0)
            .rename_axis("Sentiment")
            .reset_index(name="Frequency")
        )

        counts["Percentage"] = (
            counts["Frequency"]
            / max(len(responses), 1) * 100
        ).round(2)

        st.plotly_chart(
            px.bar(
                counts,
                x="Sentiment",
                y="Frequency",
                color="Sentiment",
                text="Percentage",
                title="Positive, Neutral and Negative Responses"
            ),
            use_container_width=True
        )

        selected_sentiments = st.multiselect(
            "Filter responses by sentiment",
            SENTIMENTS,
            default=SENTIMENTS
        )

        st.dataframe(
            responses[
                responses["sentiment"].isin(selected_sentiments)
            ][["question", "response", "sentiment"]],
            use_container_width=True,
            hide_index=True
        )

        test_comment = st.text_input(
            "Test a new student comment"
        )

        if test_comment.strip():

            cleaned_test = clean_text(test_comment)

            if cleaned_test.strip():

                st.info(
                    "Predicted sentiment (Naïve Bayes): "
                    + model_results["Naïve Bayes"]["model"]
                    .predict([cleaned_test])[0].upper()
                )

            else:

                st.warning(
                    "Please enter a comment with meaningful words."
                )


# =====================================================
# KEYWORDS USING TF-IDF AND WORDCLOUD
# =====================================================

with t_keywords:

    st.subheader(
        "Objective 2: Extract significant keywords and common issues using TF-IDF"
    )

    st.caption(
        "TF-IDF uses ONLY the selected open-ended comments. "
        "Likert-scale ratings are excluded."
    )

    if responses.empty:

        st.info("No open-ended responses selected.")

    else:

        sentiment_filter = st.selectbox(
            "Comments to analyze",
            ["All"] + SENTIMENTS,
            key="tfidf_sentiment"
        )

        subset = (
            responses
            if sentiment_filter == "All"
            or "sentiment" not in responses
            else responses[
                responses["sentiment"] == sentiment_filter
            ]
        )

        subset = subset[
            subset["cleaned"].str.strip() != ""
        ]

        if len(subset) < 2:

            st.info(
                "Not enough comments for TF-IDF in this selection."
            )

        else:

            max_features = st.slider(
                "Number of keywords",
                5,
                30,
                15
            )

            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=1000
            )

            matrix = vectorizer.fit_transform(
                subset["cleaned"]
            )

            keyword_df = pd.DataFrame({
                "Keyword": vectorizer.get_feature_names_out(),
                "Average TF-IDF": matrix.mean(axis=0).A1
            }).nlargest(
                max_features,
                "Average TF-IDF"
            )

            # ---------- WORDCLOUD ----------
            st.markdown("### TF-IDF Word Cloud")

            st.caption(
                "Mas dako ang pulong kung mas taas ang average TF-IDF score niini."
            )

            frequencies = dict(
                zip(
                    keyword_df["Keyword"],
                    keyword_df["Average TF-IDF"]
                )
            )

            if not frequencies:

                st.warning(
                    "No keyword frequencies available to generate the Word Cloud."
                )

            else:

                try:

                    cloud = WordCloud(
                        width=1400,
                        height=700,
                        background_color="white",
                        colormap="viridis",
                        prefer_horizontal=0.9,
                        collocations=False,
                        relative_scaling=0.5
                    ).generate_from_frequencies(frequencies)

                    st.image(
                        cloud.to_array(),
                        use_container_width=True
                    )

                except Exception as e:

                    st.error(
                        f"WordCloud generation error: {e}"
                    )

            st.markdown("**Top TF-IDF keywords and scores**")

            st.dataframe(
                keyword_df,
                use_container_width=True,
                hide_index=True
            )

            selected_word = st.selectbox(
                "View comments containing a keyword",
                keyword_df["Keyword"].tolist()
            )

            matched = subset[
                subset["cleaned"].str.contains(
                    rf"\b{re.escape(selected_word)}\b",
                    regex=True
                )
            ]

            st.write(
                f"{len(matched)} matching comments"
            )

            st.dataframe(
                matched[["question", "response"]],
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# PATTERNS, TRENDS AND CLUSTERING
# =====================================================

with t_patterns:

    st.subheader(
        "Objective 3: Analyze patterns and trends in student feedback data"
    )

    st.caption(
        "Identified patterns are extracted from the actual open-ended "
        "student responses for all services and facilities."
    )

    if responses.empty or "sentiment" not in responses:

        st.info(
            "Sentiment classification must run first. Select open-ended "
            "columns and check that enough comments are available."
        )

    else:

        low = responses["response"].str.lower()

        pattern_rows = []
        category_comments = {}

        for category, topic_regex in TOPICS.items():

            part = responses[
                low.str.contains(
                    topic_regex,
                    regex=True,
                    na=False
                )
            ].copy()

            category_comments[category] = part

            counts = (
                part["sentiment"]
                .value_counts()
                .reindex(SENTIMENTS, fill_value=0)
            )

            # Turn repeated words in actual comments into a short, readable pattern sentence.
            valid_comments = part[part["cleaned"].str.strip().ne("")].copy()
            if len(valid_comments) >= 2:
                combined_text = " ".join(valid_comments["cleaned"].tolist())
                word_counts = pd.Series(combined_text.split()).value_counts()
                frequent_words = set(word_counts[word_counts >= 2].index)
                raw_text = " ".join(valid_comments["response"].astype(str)).lower()
                dominant_sentiment = counts.idxmax() if counts.sum() else "neutral"

                # These sentence patterns are used only when their key ideas
                # are present in the students' actual responses.
                if category == "Enrollment / Registrar":
                    online = bool(re.search(r"online|website|portal|internet", raw_text))
                    easy = bool(re.search(r"easy|easier|convenient|simple|dali|sayun|hapsay", raw_text))
                    fast = bool(re.search(r"fast|quick|faster|paspas|dali", raw_text))
                    no_walkin = bool(re.search(r"no need.*(walk.?in|go|visit)|without.*(walk.?in|going)|dili na.*(adto|ari)|di na.*(adto|ari)|walay.*(walk.?in)", raw_text))
                    if online and (easy or fast or no_walkin):
                        details = []
                        if easy: details.append("easy and convenient")
                        if fast: details.append("fast")
                        if no_walkin: details.append("does not require an in-person visit")
                        identified_pattern = "Students appreciate the online enrollment process because it is " + ", ".join(details) + "."
                    elif online:
                        identified_pattern = "Students commonly mention the online enrollment process in their feedback."
                    elif easy or fast:
                        identified_pattern = "Students commonly describe the enrollment process as " + ("easy" if easy else "fast") + "."
                    else:
                        identified_pattern = "Students' comments about enrollment focus on " + ", ".join(list(word_counts.head(3).index)) + "."
                else:
                    try:
                        category_vectorizer = TfidfVectorizer(
                            ngram_range=(1, 2), min_df=1, max_features=500
                        )
                        category_matrix = category_vectorizer.fit_transform(
                            valid_comments["cleaned"]
                        )
                        category_terms = category_vectorizer.get_feature_names_out()
                        mean_scores = category_matrix.mean(axis=0).A1
                        top_indices = mean_scores.argsort()[::-1][:3]
                        top_terms = [category_terms[i] for i in top_indices if mean_scores[i] > 0]
                        if top_terms:
                            sentiment_word = {
                                "positive": "Students generally express satisfaction and often mention",
                                "negative": "Students commonly raise concerns about",
                                "neutral": "Students frequently mention",
                            }.get(dominant_sentiment, "Students frequently mention")
                            identified_pattern = f"{sentiment_word} {', '.join(top_terms)} in {category.lower()}."
                        else:
                            identified_pattern = f"Students have shared feedback about {category.lower()}, but no repeated topic stands out yet."
                    except ValueError:
                        identified_pattern = f"Students have shared feedback about {category.lower()}, but there is not enough repeated wording to identify a clear pattern."
            elif len(valid_comments) == 1:
                identified_pattern = "Only one response mentions this category, so a recurring pattern cannot yet be identified."
            else:
                identified_pattern = "No matching open-ended response was found for this category."

            pattern_rows.append({
                "Service / Facility": category,
                "Type": (
                    "Service" if category in SERVICES
                    else "Facility"
                ),
                "Comments": len(part),
                "Positive": int(counts["positive"]),
                "Neutral": int(counts["neutral"]),
                "Negative": int(counts["negative"]),
                "Identified Pattern": identified_pattern
            })

        pattern_df = pd.DataFrame(pattern_rows)

        st.markdown("### Identified Patterns Across All Services and Facilities")

        st.plotly_chart(
            px.bar(
                pattern_df,
                x="Service / Facility",
                y=["Positive", "Neutral", "Negative"],
                barmode="group",
                title="Sentiment pattern by service and facility"
            ),
            use_container_width=True
        )

        st.dataframe(
            pattern_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Explore Identified Pattern by Service or Facility"
        )

        selected_category = st.selectbox(
            "Choose category",
            CATEGORIES,
            key="objective3_category"
        )

        chosen_comments = category_comments[selected_category]

        st.write(
            f"**{len(chosen_comments)} responses** matched "
            f"**{selected_category}**."
        )

        selected_pattern = pattern_df.loc[
            pattern_df["Service / Facility"] == selected_category,
            "Identified Pattern"
        ].iloc[0]

        st.markdown("**Identified Pattern**")
        st.info(selected_pattern)

        if not chosen_comments.empty:

            selected_counts = (
                chosen_comments["sentiment"]
                .value_counts()
                .reindex(SENTIMENTS, fill_value=0)
                .rename_axis("Sentiment")
                .reset_index(name="Frequency")
            )

            st.plotly_chart(
                px.bar(
                    selected_counts,
                    x="Sentiment",
                    y="Frequency",
                    color="Sentiment",
                    text="Frequency",
                    title=f"Sentiment Distribution — {selected_category}"
                ),
                use_container_width=True
            )

            st.markdown("**Student Responses Related to This Category**")
            st.dataframe(
                chosen_comments[
                    ["question", "response", "sentiment"]
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No open-ended response was matched to this category. "
                "This does not automatically mean students are satisfied; "
                "the category may not have been mentioned directly."
            )

        # ---------- K-MEANS CLUSTERING ----------

        st.divider()

        st.subheader(
            "Extracted Patterns and Pattern Clustering"
        )

        st.write(
            "This section groups similar student feedback using TF-IDF "
            "and K-Means clustering to identify recurring concerns "
            "about university services and facilities."
        )

        cluster_data = responses[
            responses["cleaned"].str.strip() != ""
        ].copy().reset_index(drop=True)

        if len(cluster_data) < 3:

            st.warning(
                "At least 3 valid open-ended comments are needed "
                "for pattern clustering."
            )

        else:

            max_clusters = min(
                8,
                len(cluster_data) - 1
            )

            number_of_clusters = st.slider(
                "Number of clusters",
                min_value=2,
                max_value=max(2, max_clusters),
                value=min(4, max(2, max_clusters)),
                key="pattern_cluster_count"
            )

            cluster_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=1000
            )

            try:
                cluster_matrix = cluster_vectorizer.fit_transform(
                    cluster_data["cleaned"]
                )

                if cluster_matrix.shape[1] < 2:
                    st.warning(
                        "Not enough different keywords to perform clustering."
                    )
                else:
                    kmeans = KMeans(
                        n_clusters=number_of_clusters,
                        random_state=42,
                        n_init=10
                    )

                    cluster_labels = kmeans.fit_predict(cluster_matrix)
                    cluster_data["Cluster"] = cluster_labels + 1

                    if (
                        len(set(cluster_labels)) > 1
                        and len(set(cluster_labels)) < len(cluster_labels)
                    ):
                        score = silhouette_score(
                            cluster_matrix,
                            cluster_labels,
                            metric="cosine"
                        )
                        st.metric(
                            "K-Means Silhouette Score",
                            f"{score:.3f}"
                        )
                        st.caption(
                            "Silhouette Score evaluates how well comments "
                            "fit within their assigned clusters. It is not "
                            "a confusion matrix or classification accuracy."
                        )
                    else:
                        st.info(
                            "Silhouette Score cannot be calculated "
                            "for this clustering result."
                        )

                    feature_names = cluster_vectorizer.get_feature_names_out()
                    summary_rows = []

                    for cluster_number in sorted(cluster_data["Cluster"].unique()):
                        cluster_part = cluster_data[
                            cluster_data["Cluster"] == cluster_number
                        ]
                        cluster_vectors = cluster_matrix[cluster_part.index.to_list()]
                        average_tfidf = cluster_vectors.mean(axis=0).A1
                        top_indexes = average_tfidf.argsort()[::-1][:5]
                        top_keywords = [
                            feature_names[i] for i in top_indexes
                            if average_tfidf[i] > 0
                        ]
                        sentiment_counts = (
                            cluster_part["sentiment"]
                            .value_counts()
                            .reindex(SENTIMENTS, fill_value=0)
                        )
                        summary_rows.append({
                            "Cluster": f"Cluster {cluster_number}",
                            "Number of Comments": len(cluster_part),
                            "Identified Pattern": ", ".join(top_keywords) if top_keywords else "No clear keyword pattern",
                            "Positive": int(sentiment_counts["positive"]),
                            "Neutral": int(sentiment_counts["neutral"]),
                            "Negative": int(sentiment_counts["negative"])
                        })

                    cluster_summary = pd.DataFrame(summary_rows)
                    st.markdown("### Clustering Summary")
                    st.dataframe(
                        cluster_summary,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("### Number of Comments per Cluster")
                    cluster_chart = (
                        cluster_data["Cluster"]
                        .value_counts()
                        .sort_index()
                        .rename_axis("Cluster")
                        .reset_index(name="Comments")
                    )
                    cluster_chart["Cluster"] = (
                        "Cluster " + cluster_chart["Cluster"].astype(str)
                    )
                    st.plotly_chart(
                        px.bar(
                            cluster_chart,
                            x="Cluster",
                            y="Comments",
                            text="Comments",
                            title="Student Feedback Grouped by Similar Patterns"
                        ),
                        use_container_width=True
                    )

                    st.markdown("### Explore Cluster Patterns")
                    selected_cluster = st.selectbox(
                        "Select a cluster",
                        sorted(cluster_data["Cluster"].unique()),
                        format_func=lambda x: f"Cluster {x}",
                        key="explore_cluster"
                    )
                    selected_data = cluster_data[
                        cluster_data["Cluster"] == selected_cluster
                    ]
                    st.write(
                        f"**{len(selected_data)} student responses** "
                        f"belong to Cluster {selected_cluster}."
                    )

                    selected_matrix = cluster_matrix[selected_data.index.to_list()]
                    selected_tfidf = selected_matrix.mean(axis=0).A1
                    selected_top = selected_tfidf.argsort()[::-1][:10]
                    extracted_keywords = pd.DataFrame({
                        "Keyword": feature_names[selected_top],
                        "Average TF-IDF": selected_tfidf[selected_top]
                    })
                    st.markdown("**Identified Pattern Keywords**")
                    st.plotly_chart(
                        px.bar(
                            extracted_keywords.sort_values("Average TF-IDF"),
                            x="Average TF-IDF",
                            y="Keyword",
                            orientation="h",
                            title=f"Top Keywords in Cluster {selected_cluster}"
                        ),
                        use_container_width=True
                    )

                    st.markdown("**Original Student Feedback**")
                    st.dataframe(
                        selected_data[
                            ["question", "response", "sentiment"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("### Sentiment Distribution per Cluster")
                    selected_sentiments = (
                        selected_data["sentiment"]
                        .value_counts()
                        .reindex(SENTIMENTS, fill_value=0)
                        .rename_axis("Sentiment")
                        .reset_index(name="Frequency")
                    )
                    st.plotly_chart(
                        px.pie(
                            selected_sentiments,
                            names="Sentiment",
                            values="Frequency",
                            hole=.4,
                            title=f"Sentiment in Cluster {selected_cluster}"
                        ),
                        use_container_width=True
                    )

                    st.markdown("### Related Services and Facilities")
                    selected_comments_lower = selected_data["response"].str.lower()
                    related_categories = []
                    for category, topic_regex in TOPICS.items():
                        matched_count = int(
                            selected_comments_lower.str.contains(
                                topic_regex,
                                regex=True,
                                na=False
                            ).sum()
                        )
                        if matched_count > 0:
                            related_categories.append({
                                "Service / Facility": category,
                                "Related Comments": matched_count
                            })
                    if related_categories:
                        st.dataframe(
                            pd.DataFrame(related_categories).sort_values(
                                "Related Comments",
                                ascending=False
                            ),
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info(
                            "No specific service or facility keywords "
                            "were detected in this cluster."
                        )

                    st.caption(
                        "Note: K-Means groups comments based on word similarity. "
                        "Cluster numbers are not pre-defined topic names. "
                        "Review the extracted keywords and original comments "
                        "before interpreting each cluster."
                    )

            except ValueError as error:
                st.warning(
                    f"Pattern clustering could not be completed: {error}"
                )


# =====================================================
# SATISFACTION AND SAW RANKING
# =====================================================

with t_satisfaction:

    st.subheader(
        "Objective 4: Evaluate satisfaction levels across university "
        "services and facilities using descriptive statistics"
    )

    st.caption(
        "This objective uses Likert-scale responses, weighted means, "
        "rating distributions, and satisfaction interpretations. "
        "SAW is retained as an additional dashboard feature."
    )

    if ranking is None or ranking.empty:

        st.warning(
            "No valid Likert-scale ratings found. "
            "Check the Likert columns in Column settings."
        )

    else:

        st.metric(
            "Overall Weighted Mean",
            f"{weighted_mean:.2f}/5 — "
            f"{interpretation(weighted_mean)}"
        )

        distribution = (
            view[likert_cols]
            .apply(to_score)
            .stack()
            .dropna()
            .value_counts()
            .reindex([5, 4, 3, 2, 1], fill_value=0)
        )

        dist_df = pd.DataFrame({
            "Rating": [
                "Very Satisfied (5)",
                "Satisfied (4)",
                "Neutral (3)",
                "Dissatisfied (2)",
                "Very Dissatisfied (1)"
            ],
            "Frequency": distribution.values
        })

        st.plotly_chart(
            px.bar(
                dist_df,
                x="Rating",
                y="Frequency",
                text="Frequency",
                title="Distribution of Satisfaction Ratings"
            ),
            use_container_width=True
        )

        st.subheader("SAW Ranking")

        st.caption(
            "Set weights for the three criteria. The dashboard "
            "normalizes each criterion before calculating the SAW score."
        )

        c1, c2, c3 = st.columns(3)

        w1 = c1.slider(
            "Weight: Weighted Mean",
            0.0, 1.0, .6, .05
        )

        w2 = c2.slider(
            "Weight: % Satisfied",
            0.0, 1.0, .2, .05
        )

        w3 = c3.slider(
            "Weight: % Not Dissatisfied",
            0.0, 1.0, .2, .05
        )

        weights = [w1, w2, w3]

        if sum(weights) == 0:

            st.error(
                "At least one SAW weight must be greater than zero."
            )

        else:

            ranked_parts = []

            for kind, part in ranking.groupby(
                "Type",
                sort=False
            ):

                criteria = [
                    "Weighted Mean",
                    "% Satisfied",
                    "% Not Dissatisfied"
                ]

                normalized = part[criteria].div(
                    part[criteria].max().replace(0, 1)
                )

                part = part.copy()

                part["SAW Score"] = (
                    normalized.mul(weights).sum(axis=1)
                    / sum(weights)
                )

                part = part.sort_values(
                    "SAW Score",
                    ascending=False
                )

                part.insert(
                    0,
                    "Rank",
                    range(1, len(part) + 1)
                )

                ranked_parts.append(part)

                st.markdown(f"**{kind} ranking**")

                st.dataframe(
                    part.round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.plotly_chart(
                    px.bar(
                        part.sort_values("SAW Score"),
                        x="SAW Score",
                        y="Category",
                        orientation="h",
                        title=f"SAW Score — {kind}"
                    ),
                    use_container_width=True
                )

            final_ranking = pd.concat(
                ranked_parts,
                ignore_index=True
            )

        st.subheader(
            "Highest and lowest rated survey items"
        )

        top_bottom = st.radio(
            "Show items",
            ["Top 10 highest", "Top 10 lowest"],
            horizontal=True
        )

        st.dataframe(
            item_means.head(10)
            if top_bottom == "Top 10 highest"
            else item_means.tail(10).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# RECOMMENDATIONS AND EXPORT
# =====================================================

with t_recommend:

    st.subheader("Priority areas for improvement")

    if ranking is not None and not ranking.empty:

        lowest = ranking.nsmallest(
            5,
            "Weighted Mean"
        )

        st.plotly_chart(
            px.bar(
                lowest.sort_values("Weighted Mean"),
                x="Weighted Mean",
                y="Category",
                color="Type",
                orientation="h",
                title="Five lowest satisfaction categories"
            ),
            use_container_width=True
        )

        for _, row in lowest.iterrows():

            st.write(
                f"- **{row['Category']}** — weighted mean "
                f"{row['Weighted Mean']:.2f} "
                f"({row['Interpretation']}). "
                "Review the related student comments and "
                "prioritize improvements."
            )

    if "sentiment" in responses:

        st.subheader("Negative comments for review")

        negative = responses[
            responses["sentiment"] == "negative"
        ]

        st.dataframe(
            negative[
                ["question", "response", "sentiment"]
            ],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Download results")

    export_tables = {
        "Filtered Survey": view,
        "Open Ended Sentiment": responses
    }

    if ranking is not None:

        export_tables["Satisfaction Summary"] = ranking

    if not responses.empty:

        keyword_source = responses["cleaned"]

        if len(keyword_source) >= 2:

            v = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1
            )

            m = v.fit_transform(keyword_source)

            export_tables["TFIDF Keywords"] = pd.DataFrame({
                "Keyword": v.get_feature_names_out(),
                "Average TF-IDF": m.mean(axis=0).A1
            }).sort_values(
                "Average TF-IDF",
                ascending=False
            )

    if "sentiment" in responses:

        export_tables["Sentiment Counts"] = (
            responses["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Frequency")
        )

    if model_results:

        export_tables["Model Evaluation"] = pd.DataFrame([
            {"Algorithm": name, **result["metrics"]}
            for name, result in model_results.items()
        ])

        for name, result in model_results.items():

            safe_name = (
                name.replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )

            cm_export = pd.DataFrame(
                result["confusion_matrix"],
                index=[
                    f"Actual {s}" for s in SENTIMENTS
                ],
                columns=[
                    f"Predicted {s}" for s in SENTIMENTS
                ]
            ).reset_index(
                names="Actual / Predicted"
            )

            export_tables[
                (safe_name + "_Confusion")[:31]
            ] = cm_export

    # ---------- EXPORT CLUSTER DATA ----------

    if (
        "cluster_data" in locals()
        and not cluster_data.empty
        and "Cluster" in cluster_data.columns
    ):

        export_tables["Pattern Clusters"] = cluster_data[
            ["question", "response", "sentiment", "Cluster"]
        ]

        cluster_export_rows = []

        for cluster_number in sorted(
            cluster_data["Cluster"].unique()
        ):

            cluster_part = cluster_data[
                cluster_data["Cluster"] == cluster_number
            ]

            cluster_export_rows.append({
                "Cluster": f"Cluster {cluster_number}",
                "Number of Comments": len(cluster_part),
                "Identified Pattern": ", ".join(
                    TfidfVectorizer(
                        ngram_range=(1, 2), min_df=1, max_features=5
                    ).fit(cluster_part["cleaned"]).get_feature_names_out()
                ) if cluster_part["cleaned"].str.strip().ne("").any() else "No clear keyword pattern"
            })

        export_tables["Cluster Summary"] = pd.DataFrame(
            cluster_export_rows
        )

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        for name, table in export_tables.items():

            table.to_excel(
                writer,
                sheet_name=name[:31],
                index=False
            )

    st.download_button(
        "📥 Download dashboard results (Excel)",
        output.getvalue(),
        "ADSSU_Student_Satisfaction_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# =====================================================
# FOOTER
# =====================================================

st.caption(
    "Note: Naïve Bayes, SVM, and Logistic Regression are evaluated "
    "separately for sentiment classification. Naïve Bayes supplies "
    "the dashboard's default sentiment labels. TF-IDF extracts "
    "keywords from open-ended feedback; K-Means groups similar "
    "comments and is evaluated with Silhouette Score. Satisfaction "
    "ratings are analyzed separately using descriptive statistics."
)
