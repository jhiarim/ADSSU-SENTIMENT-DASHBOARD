import io
import os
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


def to_score(col):
    text = col.astype(str).str.strip().str.lower()
    score = text.map(LIKERT).fillna(pd.to_numeric(col, errors="coerce"))
    return score.where(score.isin([1, 2, 3, 4, 5]))


def bar(data, x, y, title):
    fig = px.bar(data, x=x, y=y, orientation="h", title=title, text_auto=".2f")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig)



SAVED = "saved_dataset"  # the dataset is kept here, so it is uploaded only once


def saved_path():
    return next((SAVED + e for e in (".xlsx", ".csv") if os.path.exists(SAVED + e)), None)


def load(path):
    """Returns (survey, labeled). An Excel file may contain a sheet named 'labeled'."""
    if path.endswith(".csv"):
        try:
            return pd.read_csv(path), None
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin1"), None
    sheets = pd.read_excel(path, sheet_name=None)
    labeled = next((sheets.pop(n) for n in list(sheets) if n.strip().lower() == "labeled"), None)
    return next(iter(sheets.values())), labeled


if saved_path() is None:
    uploaded = st.file_uploader("Upload your dataset once (Excel or CSV)", type=["xlsx", "csv"])
    if uploaded is None:
        st.stop()
    with open(SAVED + os.path.splitext(uploaded.name)[1].lower(), "wb") as out:
        out.write(uploaded.getvalue())
    st.rerun()

if st.sidebar.button("Replace dataset"):
    os.remove(saved_path())
    st.rerun()

raw, labeled = load(saved_path())
df = raw.dropna(how="all").drop_duplicates().reset_index(drop=True)
cols = list(df.columns)
likert_guess = [x for x in cols if to_score(df[x]).notna().mean() > 0.8]
text_guess = [x for x in cols if x not in likert_guess and pd.api.types.is_string_dtype(df[x])
              and df[x].dropna().astype(str).str.split().str.len().mean() > 3]

with st.sidebar.expander("Column settings"):
    likert_cols = st.multiselect("Likert-scale columns", cols, likert_guess)
    text_cols = st.multiselect("Open-ended columns", cols, text_guess)
    groups = {}
    for word in ["course", "year"]:
        options = ["-- None --"] + cols
        index = next((i for i, x in enumerate(options) if word in str(x).lower()
                      and x not in likert_guess + text_guess), 0)
        pick = st.selectbox(f"{word.title()} column", options, index=index)
        if pick != "-- None --":
            groups[word.title()] = pick

# ---------- Interactive filters ----------
st.sidebar.header("Filters")
view = df
for name, col in groups.items():
    chosen = st.sidebar.multiselect(name, sorted(df[col].dropna().unique(), key=str))
    if chosen:
        view = view[view[col].isin(chosen)]
if view.empty:
    st.warning("No respondents match these filters.")
    st.stop()

tables = {}
responses = pd.DataFrame(columns=["question", "response", "cleaned"])
if text_cols:
    responses = view[text_cols].melt(var_name="question", value_name="response",
                                     ignore_index=False).dropna()
    responses["cleaned"] = responses["response"].apply(clean_text)
    responses = responses[responses["cleaned"] != ""]
    for name, col in groups.items():
        responses[name] = view[col].reindex(responses.index).values
    responses = responses.reset_index(drop=True)

t0, t1, t2, t3, t4, t5 = st.tabs([
    "📊 Overview", "1️⃣ Sentiment", "2️⃣ Keywords", "3️⃣ Patterns & Trends",
    "4️⃣ Satisfaction", "💡 Recommendations"])

# ---------- Objective 1: Naive Bayes ----------
accuracy = None
with t1:
    st.subheader("Objective 1: Classify feedback using Naïve Bayes")
    train = None
    if labeled is not None:
        train = labeled.rename(columns=lambda c: str(c).strip().lower())
        if {"response", "sentiment"} <= set(train.columns):
            train = train.assign(cleaned=train["response"].apply(clean_text),
                                 sentiment=train["sentiment"].astype(str).str.strip().str.lower())
            train = train[train["sentiment"].isin(SENTIMENTS) & (train["cleaned"] != "")]
            train = train.drop_duplicates("cleaned")
    counts = train["sentiment"].value_counts() if train is not None and "cleaned" in train else []
    if len(counts) == 3 and counts.min() >= 5 and len(responses):
        X_train, X_test, y_train, y_test = train_test_split(
            train["cleaned"], train["sentiment"], test_size=0.2,
            random_state=42, stratify=train["sentiment"])
        model = make_pipeline(TfidfVectorizer(), MultinomialNB()).fit(X_train, y_train)
        pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, pred)
        responses["sentiment"] = model.predict(responses["cleaned"])

        share = responses["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Frequency")
        share["Percentage"] = (share["Frequency"] / len(responses) * 100).round(2)
        tables["Sentiment"] = share
        left, right = st.columns(2)
        left.plotly_chart(px.pie(share, names="Sentiment", values="Frequency", hole=0.4))
        right.plotly_chart(px.imshow(
            confusion_matrix(y_test, pred, labels=SENTIMENTS), x=SENTIMENTS, y=SENTIMENTS,
            text_auto=True, labels={"x": "Predicted", "y": "Actual"}, title="Confusion Matrix"))
        st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
        report = pd.DataFrame(classification_report(y_test, pred, output_dict=True, zero_division=0))
        tables["Classification Report"] = report.T.round(2).reset_index()
        st.dataframe(report.T.round(2))

        k = st.slider("Cross-validation folds", 3, int(min(10, counts.min())), 5)
        cv = cross_val_score(make_pipeline(TfidfVectorizer(), MultinomialNB()),
                             train["cleaned"], train["sentiment"],
                             cv=StratifiedKFold(k, shuffle=True, random_state=42))
        st.write(f"Mean cross-validation accuracy: **{cv.mean() * 100:.2f}%**")

        st.subheader("Try a comment")
        typed = st.text_input("Type any student feedback")
        if clean_text(typed):
            st.success(f"Predicted sentiment: {model.predict([clean_text(typed)])[0].upper()}")
    else:
        st.warning("Naïve Bayes needs labeled examples (at least 5 per sentiment). Download this "
                   "workbook, type positive / neutral / negative in the 'labeled' sheet, then "
                   "click 'Replace dataset' and upload it. It is the only file you need after that.")
        if len(responses):
            book = io.BytesIO()
            with pd.ExcelWriter(book, engine="openpyxl") as writer:
                raw.to_excel(writer, sheet_name="survey", index=False)
                sample = responses[["response"]].drop_duplicates()
                sample.sample(min(300, len(sample)), random_state=42).assign(sentiment="").to_excel(
                    writer, sheet_name="labeled", index=False)
            st.download_button("Download workbook for labeling", book.getvalue(), "ADSSU_dataset.xlsx")

# ---------- Objective 2: TF-IDF ----------
with t2:
    st.subheader("Objective 2: Keywords and common issues using TF-IDF")
    options = ["All"] + [x for x in SENTIMENTS if "sentiment" in responses]
    which = st.radio("Show keywords from", options, horizontal=True)
    part = responses if which == "All" else responses[responses["sentiment"] == which]
    if len(part):
        n = st.slider("Number of keywords", 5, 30, 15)
        vec = TfidfVectorizer()
        m = vec.fit_transform(part["cleaned"])
        words = pd.DataFrame({"Word": vec.get_feature_names_out(), "Average TF-IDF": m.mean(axis=0).A1})
        words = words.nlargest(n, "Average TF-IDF").round(5)
        tables["TF-IDF Keywords"] = words
        bar(words, "Average TF-IDF", "Word", f"Top keywords: {which}")
        word = st.selectbox("Click a keyword to read the comments", words["Word"])
        match = part[part["cleaned"].str.contains(rf"\b{word}\b")]
        st.write(f"{len(match)} matching comments")
        st.dataframe(match.drop(columns="cleaned"), hide_index=True)
    else:
        st.info("No comments to show.")

# ---------- Objective 3: patterns and trends ----------
with t3:
    st.subheader("Objective 3: Patterns and trends in student feedback")
    if "sentiment" in responses and len(responses):
        by = st.selectbox("Compare sentiment by", ["question"] + list(groups))
        cross = (pd.crosstab(responses[by], responses["sentiment"], normalize="index") * 100).round(2)
        tables["Sentiment Patterns"] = cross.reset_index()
        st.plotly_chart(px.bar(cross, barmode="stack", labels={"value": "Percentage"}))
        st.dataframe(cross)
    else:
        st.info("Sentiment patterns appear after Naïve Bayes is trained (see tab 1).")
    stamp = next((c for c in cols if "timestamp" in str(c).lower() or "date" in str(c).lower()), None)
    if stamp:
        days = pd.to_datetime(view[stamp], errors="coerce").dt.date.value_counts().sort_index()
        st.plotly_chart(px.line(x=days.index, y=days.values, markers=True,
                                labels={"x": "Date", "y": "Responses"}, title="Responses over time"))

# ---------- Objective 4: descriptive statistics and SAW ----------
ranking = overall = None
with t4:
    st.subheader("Objective 4: Satisfaction with services and facilities")
    scores = view[likert_cols].apply(to_score).dropna()
    if not likert_cols or scores.empty:
        st.warning("No complete Likert ratings. Check the column settings.")
    else:
        if len(likert_cols) == 70:
            guess = [CATEGORIES[i // 5] for i in range(70)]
        else:
            guess = [next((k for k in CATEGORIES if k.lower() in str(q).lower()), CATEGORIES[0])
                     for q in likert_cols]
        with st.expander("Check the category of each question"):
            mapping = st.data_editor(
                pd.DataFrame({"Item": likert_cols, "Category": guess}), hide_index=True,
                column_config={"Category": st.column_config.SelectboxColumn(options=CATEGORIES)},
                disabled=["Item"])
        answers = scores.stack()
        overall = answers.mean()
        dist = answers.value_counts().reindex([5, 4, 3, 2, 1], fill_value=0)
        dist = pd.DataFrame({"Rating": [interpret(i) for i in dist.index], "Frequency": dist.values,
                             "Percentage": (dist.values / len(answers) * 100).round(2)})
        tables["Distribution"] = dist
        st.plotly_chart(px.bar(dist, x="Rating", y="Frequency", text="Percentage"))

        rows = []
        for cat, group in mapping.groupby("Category", sort=False):
            v = scores[group["Item"]].stack()
            rows.append({"Category": cat, "Type": "Services" if cat in SERVICES else "Facilities",
                         "Weighted Mean": v.mean(), "% Satisfied": (v >= 4).mean() * 100,
                         "% Not Dissatisfied": (v > 2).mean() * 100,
                         "Interpretation": interpret(v.mean())})
        ranking = pd.DataFrame(rows)

        st.subheader("SAW Ranking")
        labels = ["Weighted Mean", "% Satisfied", "% Not Dissatisfied"]
        w = [c.slider(f"Weight: {n}", 0.0, 1.0, d) for c, n, d in
             zip(st.columns(3), labels, [0.6, 0.2, 0.2])]
        for kind, group in ranking.groupby("Type", sort=False):
            x = group[labels]
            score = (x / x.max().replace(0, 1)).mul(w).sum(axis=1) / (sum(w) or 1)
            group = group.assign(**{"SAW Score": score}).sort_values("SAW Score", ascending=False).round(4)
            group.insert(0, "Rank", range(1, len(group) + 1))
            tables[f"SAW {kind}"] = group
            st.write(f"**Ranking of {kind}**")
            st.dataframe(group.drop(columns="Type"), hide_index=True)
            bar(group, "SAW Score", "Category", f"SAW Score: {kind}")

        items = scores.mean().round(2).rename_axis("Item").reset_index(name="Weighted Mean")
        items = items.sort_values("Weighted Mean", ascending=False)
        tables["Item Means"] = items
        pick = st.radio("Show items", ["Top 10 highest", "Top 10 lowest"], horizontal=True)
        st.dataframe(items.head(10) if "highest" in pick else items.tail(10).iloc[::-1], hide_index=True)

# ---------- Overview and recommendations ----------
with t0:
    values = [("Respondents", len(view)), ("Comments", len(responses)),
              ("Weighted Mean", "—" if overall is None else f"{overall:.2f}"),
              ("Model Accuracy", "—" if accuracy is None else f"{accuracy * 100:.2f}%")]
    for column, (label, value) in zip(st.columns(4), values):
        column.markdown(f'<div class="card">{label}<h2>{value}</h2></div>', unsafe_allow_html=True)
    for name, col in groups.items():
        t = view[col].value_counts().rename_axis(name).reset_index(name="Frequency")
        t["Percentage"] = (t["Frequency"] / t["Frequency"].sum() * 100).round(2)
        tables[name] = t
        st.subheader(f"Respondents by {name}")
        st.dataframe(t, hide_index=True)

with t5:
    st.subheader("Priority areas for improvement")
    if ranking is not None:
        for _, r in ranking.nsmallest(3, "Weighted Mean").iterrows():
            st.write(f"- **{r['Category']}**: weighted mean {r['Weighted Mean']:.2f} "
                     f"({r['Interpretation']}). Review related comments and plan an action.")
    if "sentiment" in responses:
        tables["Responses"] = responses
    if tables:
        book = io.BytesIO()
        with pd.ExcelWriter(book, engine="openpyxl") as writer:
            for name, table in tables.items():
                table.to_excel(writer, sheet_name=name[:31], index=False)
        st.download_button("Download all results (Excel)", book.getvalue(), "ADSSU_Results.xlsx")
