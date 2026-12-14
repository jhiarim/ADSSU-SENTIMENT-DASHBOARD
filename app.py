import io
import re

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="ADSSU Sentiment Analysis", page_icon="📊", layout="wide")
st.markdown("""<style>
.main-header {font-size:2.3rem; font-weight:bold; color:#1f8a5b; text-align:center;
 border-bottom:3px solid #1f8a5b; padding:.5rem 0}
.sub-header {text-align:center; opacity:.75; margin:.5rem 0 1.5rem}
.card {background:linear-gradient(135deg,#1f8a5b,#1f4e79); color:white; padding:1.2rem;
 border-radius:12px; text-align:center}
.card h2 {color:white; margin:0}
</style>
<div class="main-header">🎓 ADSSU Student Satisfaction Dashboard</div>
<div class="sub-header">Data Mining-Based Sentiment Analysis of Student Satisfaction on the Quality of
Services and Facilities<br><i>TF-IDF • Naïve Bayes • Accuracy Score • SAW Ranking</i></div>""",
            unsafe_allow_html=True)

SERVICES = ["Enrollment and Registrar", "Library Services", "IT Services",
            "Guidance and Counseling", "Student Affairs", "Clinic", "Scholarship",
            "Campus Safety and Security"]
FACILITIES = ["Computer Laboratories", "Classrooms", "Comfort Rooms",
              "Library Facilities", "Internet / Wi-Fi", "Study Areas"]
CATEGORIES = SERVICES + FACILITIES
SENTIMENTS = ["positive", "neutral", "negative"]
LIKERT = {"very satisfied": 5, "satisfied": 4, "neutral": 3, "dissatisfied": 2,
          "very dissatisfied": 1, "strongly agree": 5, "agree": 4,
          "moderately agree": 3, "disagree": 2, "strongly disagree": 1}
# Negations (dili, wala, not, no) are kept on purpose: they change the sentiment.
STOPWORDS = set("""the and is are was were to of in for with on at this that it be as a an i
we they you my our very more most some because but have has so also po
kay ang sa nga ug og mga ako ko kami namo nila niya ra lang unta man naa na pa kaayo gyud""".split())


def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"http\S+|www\S+", " ", str(text).lower())
    text = re.sub(r"wi[\s-]?fi", "wifi", text)
    text = re.sub(r"comfort\s?rooms?|\bcrs\b", "cr", text)
    text = text.replace("internent", "internet")
    words = re.sub(r"[^a-zñ\s]", " ", text).split()
    return " ".join(w for w in words if len(w) > 1 and w not in STOPWORDS)


def interpret(mean):
    mean = round(mean, 2)
    for low, label in [(4.51, "Very Satisfied"), (3.51, "Satisfied"),
                       (2.51, "Neutral"), (1.51, "Dissatisfied")]:
        if mean >= low:
            return label
    return "Very Dissatisfied"


def read_file(file):
    if file.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin1")
    return pd.read_excel(file)


def to_score(col):
    text = col.astype(str).str.strip().str.lower()
    score = text.map(LIKERT).fillna(pd.to_numeric(col, errors="coerce"))
    return score.where(score.isin([1, 2, 3, 4, 5]))


def bar(data, x, y, title):
    fig = px.bar(data, x=x, y=y, orientation="h", title=title, text_auto=".2f")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig)


uploaded = st.sidebar.file_uploader("1. Survey responses (CSV/Excel)", type=["csv", "xlsx"])
labeled = st.sidebar.file_uploader("2. Labeled comments (columns: response, sentiment)",
                                   type=["csv", "xlsx"])
if uploaded is None:
    st.info("Upload your survey responses in the sidebar to begin.")
    st.stop()

raw = read_file(uploaded)
df = raw.dropna(how="all").drop_duplicates().reset_index(drop=True)
a, b, c = st.columns(3)
a.metric("Original Records", len(raw))
b.metric("Clean Records", len(df))
c.metric("Removed (empty/duplicate)", len(raw) - len(df))

# ---------- Column setup ----------
cols = list(df.columns)
likert_guess = [x for x in cols if to_score(df[x]).notna().mean() > 0.8]
text_guess = [x for x in cols if x not in likert_guess and pd.api.types.is_string_dtype(df[x])
              and df[x].dropna().astype(str).str.split().str.len().mean() > 3]


def find(word):
    options = ["-- None --"] + cols
    index = next((i for i, x in enumerate(options) if word in str(x).lower()
                  and x not in likert_guess + text_guess), 0)
    return st.sidebar.selectbox(f"{word.title()} column", options, index=index)


course_col, year_col = find("course"), find("year")
likert_cols = st.sidebar.multiselect("Likert-scale columns", cols, likert_guess)
text_cols = st.sidebar.multiselect("Open-ended columns", cols, text_guess)

tables = {}
tab1, tab2, t_saw, tab3, t_cv, t_key, tab4 = st.tabs([
    "📊 Overview", "📈 Descriptive Analysis", "🏆 SAW Ranking", "🤖 Naïve Bayes & Accuracy",
    "📋 Cross-Validation", "🔑 Keywords", "💡 Recommendations"])
cards = tab1.container()
accuracy = None

# ---------- Respondent profile ----------
with tab1:
    for name, col in [("Course", course_col), ("Year Level", year_col)]:
        if col != "-- None --":
            t = df[col].value_counts().rename_axis(name).reset_index(name="Frequency")
            t["Percentage"] = (t["Frequency"] / t["Frequency"].sum() * 100).round(2)
            tables[name] = t
            st.subheader(f"Respondents by {name}")
            st.dataframe(t, hide_index=True)
    st.dataframe(df.head(10))

# ---------- Descriptive statistics and SAW ----------
ranking = items = None
with tab2:
    if not likert_cols:
        st.warning("Select the Likert-scale columns in the sidebar.")
    else:
        scores = df[likert_cols].apply(to_score)
        # Data cleaning: exclude questionnaires with incomplete ratings
        scores = scores.dropna()
        st.write(f"{len(scores)} complete questionnaires used.")
        if scores.empty:
            st.stop()

        st.subheader("Assign each question to a category")
        if len(likert_cols) == 70:
            guess = [CATEGORIES[i // 5] for i in range(70)]
        else:
            guess = [next((k for k in CATEGORIES if k.lower() in str(q).lower()), CATEGORIES[0])
                     for q in likert_cols]
        st.caption("Check this table. The default assumes your questionnaire order.")
        mapping = st.data_editor(
            pd.DataFrame({"Item": likert_cols, "Category": guess}), hide_index=True,
            column_config={"Category": st.column_config.SelectboxColumn(options=CATEGORIES)},
            disabled=["Item"])

        answers = scores.stack()
        dist = answers.value_counts().reindex([5, 4, 3, 2, 1], fill_value=0)
        dist = pd.DataFrame({"Rating": [interpret(i) for i in dist.index],
                             "Frequency": dist.values,
                             "Percentage": (dist.values / len(answers) * 100).round(2)})
        tables["Distribution"] = dist
        st.plotly_chart(px.bar(dist, x="Rating", y="Frequency", text="Percentage",
                               title="Distribution of Likert Responses"))

        rows = []
        for cat, group in mapping.groupby("Category", sort=False):
            v = scores[group["Item"]].stack()
            rows.append({"Category": cat,
                         "Type": "Service" if cat in SERVICES else "Facility",
                         "Weighted Mean": v.mean(),
                         "% Satisfied": (v >= 4).mean() * 100,
                         "% Dissatisfied": (v <= 2).mean() * 100,
                         "Interpretation": interpret(v.mean())})
        ranking = pd.DataFrame(rows)

        with t_saw:
            st.subheader("SAW (Simple Additive Weighting) Ranking")
            st.latex(r"V_i=\sum_j w_j r_{ij},\quad r_{ij}=x_{ij}/\max_i x_{ij}")
            st.caption("Set the weights your adviser approves. They are normalized to total 1.")
            w = [st.slider("Weight: weighted mean", 0.0, 1.0, 0.6),
                 st.slider("Weight: % satisfied", 0.0, 1.0, 0.2),
                 st.slider("Weight: % not dissatisfied", 0.0, 1.0, 0.2)]
            total = sum(w) or 1
            ranked = []
            for kind, group in ranking.groupby("Type", sort=False):
                matrix_x = pd.DataFrame({
                    "Mean": group["Weighted Mean"],
                    "Satisfied": group["% Satisfied"],
                    "Not dissatisfied": 100 - group["% Dissatisfied"]})
                norm = matrix_x / matrix_x.max().replace(0, 1)
                group = group.assign(**{"SAW Score": norm.mul(w).sum(axis=1) / total})
                group = group.sort_values("SAW Score", ascending=False).round(4)
                group.insert(0, "Rank", range(1, len(group) + 1))
                ranked.append(group)
                label = "Services" if kind == "Service" else "Facilities"
                st.subheader(f"Ranking of {label}")
                st.dataframe(group, hide_index=True)
                bar(group, "SAW Score", "Category", f"SAW Score: {label}")
                with st.expander(f"Normalized matrix: {label}"):
                    st.dataframe(norm.set_index(group.sort_index()["Category"]).round(4))
                tables[f"SAW {label}"] = group
            ranking = pd.concat(ranked)
        for kind in ["Service", "Facility"]:
            bar(ranking[ranking["Type"] == kind].sort_values("Weighted Mean", ascending=False),
                "Weighted Mean", "Category", f"Weighted Mean: {kind} categories")
        st.metric("Overall Weighted Mean", f"{answers.mean():.2f}", interpret(answers.mean()),
                  delta_color="off")

        items = scores.mean().round(2).rename_axis("Item").reset_index(name="Weighted Mean")
        items = items.sort_values("Weighted Mean", ascending=False)
        tables["Item Means"] = items
        st.subheader("Top 10 highest-rated items")
        st.dataframe(items.head(10), hide_index=True)
        st.subheader("Top 10 lowest-rated items")
        st.dataframe(items.tail(10).iloc[::-1], hide_index=True)

        for name, col in [("Course", course_col), ("Year Level", year_col)]:
            if col != "-- None --":
                t = scores.mean(axis=1).groupby(df.loc[scores.index, col]).mean()
                t = t.round(2).rename_axis(name).reset_index(name="Weighted Mean")
                t["Interpretation"] = t["Weighted Mean"].apply(interpret)
                tables[f"Mean by {name}"] = t
                st.subheader(f"Satisfaction by {name}")
                st.dataframe(t, hide_index=True)

# ---------- NLP, TF-IDF and Naive Bayes ----------
words = responses = None
with tab3:
    if not text_cols:
        st.warning("Select the open-ended columns in the sidebar.")
    else:
        responses = df[text_cols].melt(var_name="question", value_name="response").dropna()
        responses["cleaned"] = responses["response"].apply(clean_text)
        responses = responses[responses["cleaned"] != ""].reset_index(drop=True)
        st.metric("Valid open-ended responses", len(responses))
        if responses.empty:
            st.stop()

        tfidf = TfidfVectorizer()
        matrix = tfidf.fit_transform(responses["cleaned"])
        words = pd.DataFrame({"Word": tfidf.get_feature_names_out(),
                              "Average TF-IDF": matrix.mean(axis=0).A1})
        words = words.nlargest(20, "Average TF-IDF").round(5)
        tables["TF-IDF Keywords"] = words
        with t_key:
            bar(words, "Average TF-IDF", "Word", "Top 20 keywords (TF-IDF)")

        st.download_button("Download responses for manual labeling",
                           responses[["question", "response"]].assign(sentiment="")
                           .to_csv(index=False).encode("utf-8-sig"),
                           "responses_to_label.csv", "text/csv")

        if labeled is None:
            st.info("Label some of those responses as positive, neutral or negative, "
                    "then upload the file in the sidebar.")
        else:
            train = read_file(labeled)
            train.columns = train.columns.str.strip().str.lower()
            if not {"response", "sentiment"} <= set(train.columns):
                st.error("The labeled file needs 'response' and 'sentiment' columns.")
                st.stop()
            train["cleaned"] = train["response"].apply(clean_text)
            train["sentiment"] = train["sentiment"].astype(str).str.strip().str.lower()
            train = train[train["sentiment"].isin(SENTIMENTS) & (train["cleaned"] != "")]
            train = train.drop_duplicates("cleaned")
            counts = train["sentiment"].value_counts()
            if len(counts) < 3 or counts.min() < 5:
                st.warning(f"Need at least 5 examples of each sentiment. Now: {counts.to_dict()}")
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    train["cleaned"], train["sentiment"], test_size=0.2,
                    random_state=42, stratify=train["sentiment"])
                model = make_pipeline(TfidfVectorizer(), MultinomialNB())
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, pred)
                st.metric("Accuracy Score", f"{accuracy * 100:.2f}%")
                st.caption(f"{len(X_train)} training and {len(X_test)} testing responses")

                report = pd.DataFrame(classification_report(
                    y_test, pred, output_dict=True, zero_division=0)).T.round(2)
                tables["Classification Report"] = report.reset_index()
                st.dataframe(report)
                st.plotly_chart(px.imshow(
                    confusion_matrix(y_test, pred, labels=SENTIMENTS),
                    x=SENTIMENTS, y=SENTIMENTS, text_auto=True,
                    labels={"x": "Predicted", "y": "Actual"}, title="Confusion Matrix"))

                with t_cv:
                    st.subheader("Stratified K-Fold Cross-Validation")
                    top_k = int(min(10, counts.min()))
                    k = st.slider("Number of folds", 3, top_k, 5)
                    cv = cross_val_score(
                        make_pipeline(TfidfVectorizer(), MultinomialNB()),
                        train["cleaned"], train["sentiment"],
                        cv=StratifiedKFold(k, shuffle=True, random_state=42))
                    folds = pd.DataFrame({"Fold": range(1, k + 1), "Accuracy (%)": (cv * 100).round(2)})
                    tables["Cross Validation"] = folds
                    st.metric("Mean accuracy", f"{cv.mean() * 100:.2f}%",
                              f"± {cv.std() * 100:.2f}", delta_color="off")
                    st.plotly_chart(px.bar(folds, x="Fold", y="Accuracy (%)", text="Accuracy (%)"))

                with t_key:
                    st.subheader("Most indicative words per sentiment (Naïve Bayes)")
                    names = model[0].get_feature_names_out()
                    for column, label, probs in zip(st.columns(3), model[-1].classes_,
                                                    model[-1].feature_log_prob_):
                        column.write(f"**{label.title()}**")
                        # compare with the average of all classes to skip common words
                        lift = probs - model[-1].feature_log_prob_.mean(axis=0)
                        column.write(", ".join(names[lift.argsort()[::-1][:10]]))

                responses["sentiment"] = model.predict(responses["cleaned"])
                share = responses["sentiment"].value_counts().rename_axis("Sentiment")
                share = share.reset_index(name="Frequency")
                share["Percentage"] = (share["Frequency"] / len(responses) * 100).round(2)
                tables["Sentiment"] = share
                st.plotly_chart(px.pie(share, names="Sentiment", values="Frequency", hole=0.4,
                                       title="Predicted Sentiment Distribution"))
                st.dataframe(share, hide_index=True)

        with t_key:
            st.subheader("Explore feedback by keyword")
            word = st.selectbox("Keyword", words["Word"])
            match = responses[responses["cleaned"].str.contains(rf"\b{word}\b")]
            st.write(f"{len(match)} matching responses")
            if "sentiment" in match:
                st.write(match["sentiment"].value_counts().to_dict())
            st.dataframe(match.drop(columns="cleaned"), hide_index=True)

# ---------- Summary, recommendations, export ----------
with tab4:
    st.subheader("Areas for improvement")
    if ranking is not None:
        for _, r in ranking.sort_values("Weighted Mean").head(3).iterrows():
            st.write(f"- **{r['Category']}**: mean {r['Weighted Mean']:.2f} "
                     f"({r['Interpretation']}), {r['% Dissatisfied']:.1f}% dissatisfied. "
                     "Review related comments and plan an action.")
    if responses is not None and "sentiment" in responses:
        negative = responses[responses["sentiment"] == "negative"]["cleaned"]
        if len(negative):
            vec = TfidfVectorizer()
            m = vec.fit_transform(negative)
            top = pd.Series(m.mean(axis=0).A1, index=vec.get_feature_names_out()).nlargest(10)
            st.write("**Common terms in negative feedback:** " + ", ".join(top.index))
        tables["Responses"] = responses

    if tables:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for name, table in tables.items():
                table.to_excel(writer, sheet_name=name[:31], index=False)
        st.download_button("Download all results (Excel)", buffer.getvalue(),
                           "ADSSU_Results.xlsx")

# ---------- Overview cards ----------
with cards:
    values = [("Respondents", len(df)),
              ("Open-ended Responses", "—" if responses is None else len(responses)),
              ("Overall Weighted Mean", "—" if ranking is None else f"{answers.mean():.2f}"),
              ("Model Accuracy", "—" if accuracy is None else f"{accuracy * 100:.2f}%")]
    for column, (label, value) in zip(st.columns(4), values):
        column.markdown(f'<div class="card">{label}<h2>{value}</h2></div>', unsafe_allow_html=True)
    st.write("")
