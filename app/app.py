import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

st.set_page_config(page_title="Smart Library", page_icon="📚", layout="wide")

# --- טעינת נתונים ומודלים ---
@st.cache_data
def load_data():
    df = pd.read_csv("data/library_data.csv")
    df = df.dropna(subset=["month"]).copy()
    df["year_published"] = df["year_published"].fillna(df["year_published"].median())
    df["condition"] = df["condition"].fillna(df["condition"].mode()[0])
    df["book_age"] = 2026 - df["year_published"]
    df["avg_monthly_borrows"] = df["borrows_last_6_months"] / 6
    df["borrows_per_copy"] = df["previous_month_borrows"] / (df["available_copies"] + 1)
    return df

@st.cache_resource
def load_models():
    reg = joblib.load("models/regression_model.pkl")
    cls = joblib.load("models/classification_model.pkl")
    return reg, cls

df = load_data()

models_exist = (
    os.path.exists("models/regression_model.pkl")
    and os.path.exists("models/classification_model.pkl")
)
if models_exist:
    reg_model, cls_model = load_models()

st.title("📚 Smart Library – מערכת חכמה לחיזוי ביקוש ופופולריות ספרים")

tab1, tab2, tab3 = st.tabs(["📊 דשבורד תמונת מצב", "🔮 חיזוי עבור ספר", "💡 המלצות למנהל הספרייה"])

# ==========================================
# טאב 1: Dashboard
# ==========================================
with tab1:
    st.subheader("תמונת מצב של הספרייה")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("מספר רשומות במאגר", len(df))
    col2.metric("מספר ספרים ייחודיים", df["book_id"].nunique())
    col3.metric("ממוצע השאלות צפוי", f"{df['expected_demand_next_month'].mean():.1f}")
    col4.metric("שפה דומיננטית", df["language"].mode()[0])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**התפלגות ספרים לפי ז'אנר**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, y="genre", order=df["genre"].value_counts().index, ax=ax)
        st.pyplot(fig)

    with c2:
        st.markdown("**התפלגות ספרים לפי רמת פופולריות**")
        fig, ax = plt.subplots(figsize=(6, 4))
        order = ["Low", "Medium", "High", "Top"]
        sns.countplot(data=df, x="popularity_level", order=order, ax=ax)
        st.pyplot(fig)

    st.markdown("**קשר בין השאלות בחודש הקודם לביקוש הצפוי בחודש הבא**")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x="previous_month_borrows", y="expected_demand_next_month", alpha=0.5, ax=ax)
    st.pyplot(fig)

# ==========================================
# טאב 2: חיזוי עבור ספר
# ==========================================
with tab2:
    st.subheader("חיזוי ביקוש ופופולריות לספר")
    if not models_exist:
        st.warning("קובצי המודלים לא נמצאו בתיקיית models. יש להריץ קודם את מחברות 03 ו-04 כדי לשמור אותם.")
    else:
        mode = st.radio("בחר אופן הזנה:", ["בחירת ספר קיים מהמאגר", "הזנת מאפיינים של ספר חדש"])

        if mode == "בחירת ספר קיים מהמאגר":
            selected_id = st.selectbox("בחר book_id:", sorted(df["book_id"].unique()))
            row = df[df["book_id"] == selected_id].iloc[[-1]].copy()
            input_df = row.drop(columns=["book_id", "expected_demand_next_month", "popularity_level"])
            st.dataframe(input_df)
        else:
            c1, c2, c3 = st.columns(3)
            pages = c1.number_input("מספר עמודים", 50, 1500, 300)
            year_published = c2.number_input("שנת הוצאה", 1900, 2026, 2020)
            genre = c3.selectbox("ז'אנר", sorted(df["genre"].unique()))
            language = c1.selectbox("שפה", sorted(df["language"].unique()))
            condition = c2.selectbox("מצב הספר", ["Poor", "Fair", "Good", "New"])
            author_popularity = c3.slider("פופולריות מחבר", 0.0, 100.0, 50.0)
            available_copies = c1.number_input("עותקים זמינים", 0, 50, 5)
            prev_borrows = c2.number_input("השאלות בחודש קודם", 0, 200, 20)
            month = c3.number_input("חודש", 1, 12, 6)
            b3 = c1.number_input("השאלות ב-3 חודשים אחרונים", 0, 600, 60)
            b6 = c2.number_input("השאלות ב-6 חודשים אחרונים", 0, 1200, 120)
            avg_days = c3.number_input("משך השאלה ממוצע (ימים)", 1, 60, 21)

            input_df = pd.DataFrame([{
                "pages": pages,
                "year_published": year_published,
                "genre": genre,
                "language": language,
                "condition": condition,
                "author_popularity": author_popularity,
                "available_copies": available_copies,
                "previous_month_borrows": prev_borrows,
                "month": month,
                "borrows_last_3_months": b3,
                "borrows_last_6_months": b6,
                "avg_borrow_days": avg_days,
                "book_age": 2026 - year_published,
                "avg_monthly_borrows": b6 / 6,
                "borrows_per_copy": prev_borrows / (available_copies + 1),
            }])

        if st.button("הפעל חיזוי"):
            pred_demand = reg_model.predict(input_df)[0]
            pred_pop = cls_model.predict(input_df)[0]

            r1, r2 = st.columns(2)
            r1.success(f"תחזית השאלות בחודש הבא: **{pred_demand:.1f}**")
            r2.info(f"רמת פופולריות חזויה: **{pred_pop}**")
            st.caption("המודלים בשימוש: מודל רגרסיה (regression_model.pkl) ומודל סיווג (classification_model.pkl)")

# ==========================================
# טאב 3: המלצות למנהל הספרייה
# ==========================================
with tab3:
    st.subheader("המלצות לניהול מלאי הספרייה")

    st.markdown("**1. ספרים שמומלץ לשקול להגדיל בהם את המלאי (עומס השאלות גבוה ביחס לעותקים)**")
    high_load = df.sort_values(by="borrows_per_copy", ascending=False)[
        ["book_id", "genre", "language", "available_copies", "previous_month_borrows", "borrows_per_copy"]
    ].head(10)
    st.dataframe(high_load)

    st.markdown("**2. הז'אנרים עם ממוצע הביקוש הצפוי הגבוה ביותר**")
    top_genres = df.groupby("genre")["expected_demand_next_month"].mean().sort_values(ascending=False).head(5)
    st.bar_chart(top_genres)

    st.markdown("**3. ספרים שמציגים ירידה בביקוש (חודש קודם נמוך מהממוצע החצי-שנתי)**")
    declining = df[df["previous_month_borrows"] < df["avg_monthly_borrows"] * 0.7][
        ["book_id", "genre", "previous_month_borrows", "avg_monthly_borrows", "expected_demand_next_month"]
    ].head(10)
    st.dataframe(declining)