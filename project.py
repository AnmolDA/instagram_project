import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime
import io
import config

# MODULE 1: DATA VALIDATION CLASS (OOP)

class DataValidator:
    def __init__(self, dataframe):
        self.df = dataframe

    def check_nulls(self):
        null_count = self.df.isnull().sum().sum()
        if null_count > 0:
            return f"{null_count} missing values found."
        return "No missing values."

    def check_duplicates(self):
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            return f"{duplicates} duplicate records found."
        return "No duplicate records."

    def summary(self):
        rows, cols = self.df.shape
        return f"Processing {rows} records and {cols} columns."

    def get_data_types(self):
        return self.df.dtypes.reset_index().rename(
            columns={"index": "Column", 0: "Type"}
        )

    def get_null_report(self):
        null_df = self.df.isnull().sum().reset_index()
        null_df.columns = ["Column", "Null Count"]
        null_df["% Missing"] = (null_df["Null Count"] / len(self.df) * 100).round(2)
        return null_df[null_df["Null Count"] > 0]


# MODULE 2: SQL-STYLE QUERY ENGINE CLASS (OOP)

class SQLQueryEngine:
    def __init__(self, dataframe):
        self.df = dataframe

    def group_by_mean(self, group_col, value_col, order=True):
        result = self.df.groupby(group_col)[value_col].mean().reset_index()
        result.columns = [group_col, f"avg_{value_col}"]
        if order:
            result = result.sort_values(f"avg_{value_col}", ascending=False)
        return result

    def group_by_sum(self, group_col, value_col, order=True):
        result = self.df.groupby(group_col)[value_col].sum().reset_index()
        result.columns = [group_col, f"total_{value_col}"]
        if order:
            result = result.sort_values(f"total_{value_col}", ascending=False)
        return result

    def top_n(self, col, n=10, ascending=False):
        return self.df.nlargest(n, col) if not ascending else self.df.nsmallest(n, col)

    def having_filter(self, group_col, value_col, agg="mean", threshold=0, above=True):
        if agg == "mean":
            grouped = self.df.groupby(group_col)[value_col].mean()
        elif agg == "sum":
            grouped = self.df.groupby(group_col)[value_col].sum()
        else:
            grouped = self.df.groupby(group_col)[value_col].count()
        if above:
            return grouped[grouped > threshold].reset_index()
        return grouped[grouped < threshold].reset_index()

    def run_custom_query(self, query_str):
        try:
            return self.df.query(query_str)
        except Exception as e:
            return str(e)


# MODULE 3: SAMPLE DATA GENERATION

@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    days = 180
    post_types = ["Reel", "Image", "Carousel", "IGTV"]
    weights = [0.40, 0.30, 0.20, 0.10]
    data = {
        "Date": pd.date_range(start="2024-01-01", periods=days),
        "Post_Type": np.random.choice(post_types, days, p=weights),
        "Impressions": np.random.randint(1000, 15000, days),
        "Reach": np.random.randint(800, 12000, days),
        "Likes": np.random.randint(50, 2000, days),
        "Comments": np.random.randint(5, 300, days),
        "Shares": np.random.randint(2, 150, days),
        "Saves": np.random.randint(10, 500, days),
        "Follows": np.random.randint(0, 50, days),
        "Hour_Posted": np.random.randint(0, 24, days),
        "Caption_Length": np.random.randint(10, 2200, days),
        "Hashtag_Count": np.random.randint(0, 30, days),
        "Story_Replies": np.random.randint(0, 80, days),
        "Profile_Visits": np.random.randint(10, 500, days),
    }
    df = pd.DataFrame(data)
    return process_data(df)


def process_data(df):
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Day_of_Week"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.strftime("%b %Y")
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["ER_Percentage"] = (
        (df["Likes"] + df["Comments"] + df["Shares"] + df["Saves"]) / df["Impressions"]
    ) * 100
    df["Virality_Score"] = (
        (df["Shares"] * 3 + df["Saves"] * 2 + df["Comments"] * 1.5 + df["Likes"])
        / df["Reach"]
    ) * 100
    df["Reach_Rate"] = (df["Reach"] / df["Impressions"]) * 100
    # BUG FIX 4: convert to plain string so groupby never chokes on NaN categories
    df["ER_Band"] = pd.cut(
        df["ER_Percentage"],
        bins=[0, 5, 15, 30, 100],
        labels=["Low", "Medium", "High", "Viral"],
    ).astype(str)
    return df


# BUG FIX 1: Robust CSV upload
def load_uploaded_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        return None, f"Could not read file: {e}"

    required = ["Likes", "Comments", "Shares", "Saves", "Impressions", "Reach"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"

    if "Date" not in df.columns:
        df["Date"] = pd.date_range(start="2024-01-01", periods=len(df))
        st.sidebar.warning("No 'Date' column found — dates were auto-generated.")

    optional_defaults = {
        "Follows": 0, "Hour_Posted": 12, "Caption_Length": 100,
        "Hashtag_Count": 10, "Story_Replies": 0, "Profile_Visits": 0, "Post_Type": "Image",
    }
    for col, default in optional_defaults.items():
        if col not in df.columns:
            df[col] = default

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=required, inplace=True)

    if df.empty:
        return None, "No valid rows after cleaning. Check your CSV values."

    return process_data(df), None


# PAGE CONFIG
st.set_page_config(page_title=config.APP_TITLE, layout="wide", page_icon="📊")

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #7b2cbf 0%, #c77dff 100%);
        padding: 20px 30px; border-radius: 12px; margin-bottom: 20px; color: black;
    }
    .kpi-label { font-size: 0.8rem; color: #888; font-weight: 600; text-transform: uppercase; }
    .stTabs [data-baseweb="tab"] { font-size: 14px; font-weight: 600; }
    .insight-box {
        background: #f8f0ff; border-left: 4px solid #7b2cbf;
        padding: 12px 16px; border-radius: 6px; margin: 8px 0;
    }
</style>""", unsafe_allow_html=True)

st.markdown(f"""
<div class="main-header">
    <h2 style="margin:0;"> {config.APP_TITLE}</h2>
    <p style="margin:4px 0 0 0; opacity:0.85;">
        {config.DEVELOPER_NAME} &nbsp;|&nbsp; {config.COURSE} &nbsp;|&nbsp; {config.PROJECT_PERIOD}
    </p>
</div>""", unsafe_allow_html=True)


# MODULE 4: SIDEBAR — DATA INPUT & FILTERS
st.sidebar.title("⚙️ Controls")
st.sidebar.markdown("---")
data_source = st.sidebar.radio("Data Source", ["Use Sample Data", "Upload CSV"])

df = None
if data_source == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload Instagram CSV", type=["csv"])
    if uploaded:
        df, err = load_uploaded_data(uploaded)
        if err:
            st.sidebar.error(err)
            df = None
        else:
            st.sidebar.success("✅ File loaded successfully!")
    if df is None:
        st.sidebar.info("Using sample data until a valid file is uploaded.")
        df = generate_sample_data()
else:
    df = generate_sample_data()
    st.sidebar.success("Sample data loaded.")

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filters")

selected_types = st.sidebar.multiselect(
    "Post Type", options=df["Post_Type"].unique(), default=df["Post_Type"].unique()
)

# BUG FIX 3: Handle single-date selection without IndexError
date_input = st.sidebar.date_input("Date Range", [df["Date"].min(), df["Date"].max()])
if isinstance(date_input, (list, tuple)) and len(date_input) == 2:
    date_start, date_end = date_input
else:
    date_start = date_input[0] if isinstance(date_input, (list, tuple)) else date_input
    date_end = df["Date"].max().date()

er_min, er_max = float(df["ER_Percentage"].min()), float(df["ER_Percentage"].max())
er_filter = st.sidebar.slider("Min Engagement Rate (%)", er_min, er_max, er_min, 0.5)

mask = (
    df["Post_Type"].isin(selected_types)
    & (df["Date"] >= pd.to_datetime(date_start))
    & (df["Date"] <= pd.to_datetime(date_end))
    & (df["ER_Percentage"] >= er_filter)
)
f_df = df.loc[mask].copy()

# MODULE 5: DATA VALIDATION DISPLAY
st.sidebar.markdown("---")
st.sidebar.subheader("🩺 Data Health")
validator = DataValidator(f_df)
st.sidebar.success(validator.check_nulls())
st.sidebar.info(validator.check_duplicates())
st.sidebar.caption(validator.summary())


# MODULE 6: KPI METRICS
sql = SQLQueryEngine(f_df)
best_type = sql.group_by_mean("Post_Type", "ER_Percentage").iloc[0]["Post_Type"]
best_day = sql.group_by_mean("Day_of_Week", "ER_Percentage").iloc[0]["Day_of_Week"]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("📢 Total Reach", f"{f_df['Reach'].sum():,}")
col2.metric("💬 Avg Engagement", f"{f_df['ER_Percentage'].mean():.2f}%")
col3.metric("👥 Follower Growth", f"{f_df['Follows'].sum():,}")
col4.metric("🏆 Best Format", best_type)
col5.metric("🔥 Avg Virality", f"{f_df['Virality_Score'].mean():.2f}")
st.divider()


# MODULE 7: TABS
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📈 Growth Trends", "⏰ Posting Time", "📊 Content Analysis", "🔗 Correlation",
    "🧮 SQL Query Lab", "📋 Data Quality", "💡 Recommendations", "🗃️ Raw Data",
])

# ── TAB 1: GROWTH TRENDS ──────────────────
with tab1:
    st.subheader("Reach & Impression Trends Over Time")
    granularity = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], horizontal=True)
    if granularity == "Daily":
        trend_df = f_df.groupby("Date")[["Reach", "Impressions", "Likes", "Follows"]].sum().reset_index()
        x_col = "Date"
    elif granularity == "Weekly":
        trend_df = f_df.groupby("Week")[["Reach", "Impressions", "Likes", "Follows"]].sum().reset_index()
        x_col = "Week"
    else:
        trend_df = f_df.groupby("Month")[["Reach", "Impressions", "Likes", "Follows"]].sum().reset_index()
        x_col = "Month"

    fig_area = px.area(trend_df, x=x_col, y=["Reach", "Impressions"],
        color_discrete_sequence=["#9a52d1", "#c77dff"],
        labels={"value": "Count", "variable": "Metric"})
    fig_area.update_layout(hovermode="x unified")
    st.plotly_chart(fig_area, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_likes = px.bar(trend_df, x=x_col, y="Likes", title="Likes Over Time",
            color_discrete_sequence=["#e040fb"])
        st.plotly_chart(fig_likes, use_container_width=True)
    with col_b:
        fig_follows = px.line(trend_df, x=x_col, y="Follows", title="Follower Growth Over Time",
            markers=True, color_discrete_sequence=["#00b4d8"])
        st.plotly_chart(fig_follows, use_container_width=True)


# ── TAB 2: POSTING TIME ──────────────────
with tab2:
    st.subheader("Best Time to Post — Engagement Heatmap")
    days_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = f_df.pivot_table(index="Day_of_Week", columns="Hour_Posted",
        values="ER_Percentage", aggfunc="mean").reindex(days_order)
    fig_heat = px.imshow(pivot, color_continuous_scale="Plasma",
        labels=dict(x="Hour of Day", y="Day of Week", color="Avg ER%"),
        title="Engagement Rate by Day & Hour")
    st.plotly_chart(fig_heat, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        hourly = sql.group_by_mean("Hour_Posted", "ER_Percentage", order=True)
        fig_hour = px.bar(hourly, x="Hour_Posted", y="avg_ER_Percentage",
            title="Avg Engagement by Posting Hour",
            color="avg_ER_Percentage", color_continuous_scale="Purples")
        st.plotly_chart(fig_hour, use_container_width=True)
    with col_b:
        daily = sql.group_by_mean("Day_of_Week", "ER_Percentage", order=False)
        daily["Day_of_Week"] = pd.Categorical(daily["Day_of_Week"], categories=days_order, ordered=True)
        daily = daily.sort_values("Day_of_Week")
        fig_day = px.bar(daily, x="Day_of_Week", y="avg_ER_Percentage",
            title="Avg Engagement by Day of Week",
            color="avg_ER_Percentage", color_continuous_scale="Magma")
        st.plotly_chart(fig_day, use_container_width=True)


# ── TAB 3: CONTENT ANALYSIS ──────────────
with tab3:
    st.subheader("Content Performance Analysis")
    col_a, col_b = st.columns(2)
    with col_a:
        type_er = sql.group_by_mean("Post_Type", "ER_Percentage")
        fig_type = px.bar(type_er, x="Post_Type", y="avg_ER_Percentage",
            title="Avg Engagement Rate by Post Type", color="Post_Type",
            color_discrete_sequence=px.colors.qualitative.Vivid)
        st.plotly_chart(fig_type, use_container_width=True)
    with col_b:
        type_reach = sql.group_by_sum("Post_Type", "Reach")
        fig_pie = px.pie(type_reach, names="Post_Type", values="total_Reach",
            title="Total Reach Share by Post Type",
            color_discrete_sequence=px.colors.qualitative.Vivid)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("#### Multi-Metric Comparison by Post Type")
    metrics_compare = f_df.groupby("Post_Type")[["Likes","Comments","Shares","Saves"]].mean().reset_index()
    fig_grouped = px.bar(metrics_compare.melt(id_vars="Post_Type"),
        x="Post_Type", y="value", color="variable", barmode="group",
        title="Avg Interactions by Post Type",
        labels={"value": "Average Count", "variable": "Metric"},
        color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig_grouped, use_container_width=True)

    st.markdown("#### Virality Score Distribution")
    fig_vir = px.histogram(f_df, x="Virality_Score", color="Post_Type",
        nbins=40, barmode="overlay", opacity=0.7,
        title="Virality Score Distribution by Post Type",
        color_discrete_sequence=px.colors.qualitative.Vivid)
    st.plotly_chart(fig_vir, use_container_width=True)

    st.markdown("#### Engagement Band Breakdown (SQL-style CASE WHEN)")
    # BUG FIX 4: filter out "nan" string rows before groupby
    band_counts = (
        f_df[f_df["ER_Band"] != "nan"]
        .groupby(["Post_Type", "ER_Band"]).size().reset_index(name="Count")
    )
    fig_band = px.bar(band_counts, x="Post_Type", y="Count", color="ER_Band",
        barmode="stack", title="Posts by Engagement Band per Type",
        color_discrete_map={"Low":"#ff6b6b","Medium":"#ffd93d","High":"#6bcb77","Viral":"#4d96ff"})
    st.plotly_chart(fig_band, use_container_width=True)


# ── TAB 4: CORRELATION ──────────────────
with tab4:
    st.subheader("Correlation Analysis — What Drives Engagement?")
    numeric_cols = ["Impressions","Reach","Likes","Comments","Shares","Saves","Follows",
        "Hour_Posted","Caption_Length","Hashtag_Count","ER_Percentage","Virality_Score"]
    corr_matrix = f_df[numeric_cols].corr()
    fig_corr = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
        title="Correlation Matrix (All Metrics)", aspect="auto")
    fig_corr.update_layout(height=550)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("#### Scatter: Explore Any Two Metrics")
    col_a, col_b = st.columns(2)
    with col_a:
        x_var = st.selectbox("X Axis", numeric_cols, index=0)
    with col_b:
        y_var = st.selectbox("Y Axis", numeric_cols, index=10)

    # BUG FIX 2: manual trendline via numpy — no statsmodels dependency needed
    fig_scatter = px.scatter(f_df, x=x_var, y=y_var, color="Post_Type",
        hover_data=["Date", "ER_Percentage"], title=f"{x_var} vs {y_var}",
        color_discrete_sequence=px.colors.qualitative.Vivid)
    valid = f_df[[x_var, y_var]].dropna()
    if len(valid) > 1:
        m, b = np.polyfit(valid[x_var], valid[y_var], 1)
        x_line = np.linspace(valid[x_var].min(), valid[x_var].max(), 100)
        fig_scatter.add_trace(go.Scatter(x=x_line, y=m*x_line+b, mode="lines",
            name="Trend", line=dict(color="black", dash="dash", width=2)))
    st.plotly_chart(fig_scatter, use_container_width=True)

    corr_val = f_df[[x_var, y_var]].corr().iloc[0, 1]
    strength = "strong" if abs(corr_val) > 0.6 else "moderate" if abs(corr_val) > 0.3 else "weak"
    direction = "positive" if corr_val > 0 else "negative"
    st.markdown(f"""<div class="insight-box" style="color: black;">
        Pearson correlation between <b>{x_var}</b> and <b>{y_var}</b>: <b>{corr_val:.3f}</b><br>
        → This is a <b>{strength} {direction}</b> correlation.</div>""", unsafe_allow_html=True)

    st.markdown("#### Hashtag Count vs Engagement Rate")
    fig_hash = px.scatter(f_df, x="Hashtag_Count", y="ER_Percentage", color="Post_Type",
        title="Do More Hashtags = Higher Engagement?",
        color_discrete_sequence=px.colors.qualitative.Vivid)
    valid_h = f_df[["Hashtag_Count","ER_Percentage"]].dropna()
    if len(valid_h) > 1:
        m, b = np.polyfit(valid_h["Hashtag_Count"], valid_h["ER_Percentage"], 1)
        x_line = np.linspace(valid_h["Hashtag_Count"].min(), valid_h["Hashtag_Count"].max(), 100)
        fig_hash.add_trace(go.Scatter(x=x_line, y=m*x_line+b, mode="lines",
            name="Trend", line=dict(color="black", dash="dash", width=2)))
    st.plotly_chart(fig_hash, use_container_width=True)

    st.markdown("#### Caption Length vs Engagement Rate")
    fig_cap = px.scatter(f_df, x="Caption_Length", y="ER_Percentage", color="Post_Type",
        title="Does Caption Length Affect Engagement?",
        color_discrete_sequence=px.colors.qualitative.Pastel)
    valid_c = f_df[["Caption_Length","ER_Percentage"]].dropna()
    if len(valid_c) > 1:
        m, b = np.polyfit(valid_c["Caption_Length"], valid_c["ER_Percentage"], 1)
        x_line = np.linspace(valid_c["Caption_Length"].min(), valid_c["Caption_Length"].max(), 100)
        fig_cap.add_trace(go.Scatter(x=x_line, y=m*x_line+b, mode="lines",
            name="Trend", line=dict(color="black", dash="dash", width=2)))
    st.plotly_chart(fig_cap, use_container_width=True)


# ── TAB 5: SQL QUERY LAB ─────────────────
with tab5:
    st.subheader("SQL Query Lab")
    st.markdown("Run SQL-style GROUP BY / aggregation queries using the `SQLQueryEngine` class.")

    query_options = [
        "Top 5 posts by Virality Score",
        "Avg Engagement Rate by Post Type (GROUP BY)",
        "Total Reach by Day of Week (GROUP BY + ORDER BY)",
        "Posts with ER > 20% (HAVING)",
        "Avg Saves by Hour Posted",
    ]
    selected_query = st.selectbox("Choose a pre-built query", query_options)

    # BUG FIX 5: always initialise result before use
    result = pd.DataFrame()

    if selected_query == "Top 5 posts by Virality Score":
        result = sql.top_n("Virality_Score", n=5)[["Date","Post_Type","Virality_Score","ER_Percentage","Reach"]]
        st.code("SELECT Date, Post_Type, Virality_Score, ER_Percentage, Reach\nFROM posts\nORDER BY Virality_Score DESC\nLIMIT 5;", language="sql")
    elif selected_query == "Avg Engagement Rate by Post Type (GROUP BY)":
        result = sql.group_by_mean("Post_Type", "ER_Percentage")
        st.code("SELECT Post_Type, AVG(ER_Percentage) AS avg_ER\nFROM posts\nGROUP BY Post_Type\nORDER BY avg_ER DESC;", language="sql")
    elif selected_query == "Total Reach by Day of Week (GROUP BY + ORDER BY)":
        result = sql.group_by_sum("Day_of_Week", "Reach")
        st.code("SELECT Day_of_Week, SUM(Reach) AS total_Reach\nFROM posts\nGROUP BY Day_of_Week\nORDER BY total_Reach DESC;", language="sql")
    elif selected_query == "Posts with ER > 20% (HAVING)":
        result = sql.having_filter("Post_Type", "ER_Percentage", agg="mean", threshold=20, above=True)
        st.code("SELECT Post_Type, AVG(ER_Percentage)\nFROM posts\nGROUP BY Post_Type\nHAVING AVG(ER_Percentage) > 20;", language="sql")
    elif selected_query == "Avg Saves by Hour Posted":
        result = sql.group_by_mean("Hour_Posted", "Saves")
        st.code("SELECT Hour_Posted, AVG(Saves) AS avg_Saves\nFROM posts\nGROUP BY Hour_Posted\nORDER BY avg_Saves DESC;", language="sql")

    if not result.empty:
        st.dataframe(result, use_container_width=True)
    else:
        st.info("No results to display.")

    st.markdown("---")
    st.markdown("#### Custom pandas Query (SQL WHERE equivalent)")
    st.caption("Example: `Post_Type == 'Reel' and ER_Percentage > 15`")
    custom_q = st.text_input("Enter filter expression")
    if custom_q:
        custom_result = sql.run_custom_query(custom_q)
        if isinstance(custom_result, str):
            st.error(f"Query error: {custom_result}")
        else:
            st.success(f"{len(custom_result)} records matched.")
            st.dataframe(custom_result, use_container_width=True)


# ── TAB 6: DATA QUALITY ──────────────────
with tab6:
    st.subheader("Data Quality Report")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Records", len(f_df))
    col_b.metric("Total Columns", f_df.shape[1])
    col_c.metric("Missing Values", int(f_df.isnull().sum().sum()))

    st.markdown("#### Column Data Types")
    dtype_df = f_df.dtypes.reset_index()
    dtype_df.columns = ["Column", "Data Type"]
    dtype_df["Data Type"] = dtype_df["Data Type"].astype(str)
    st.dataframe(dtype_df, use_container_width=True)

    st.markdown("#### Descriptive Statistics")
    st.dataframe(f_df.describe().round(2), use_container_width=True)

    st.markdown("#### Outlier Detection (IQR Method)")
    numeric_only = f_df.select_dtypes(include=np.number).columns.tolist()
    outlier_col = st.selectbox("Select column to check outliers", numeric_only)

    Q1 = f_df[outlier_col].quantile(0.25)
    Q3 = f_df[outlier_col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = f_df[(f_df[outlier_col] < lower) | (f_df[outlier_col] > upper)]

    st.markdown(f"""<div class="insight-box" style="color: black;">
        IQR Range: <b>{Q1:.2f} – {Q3:.2f}</b> &nbsp;|&nbsp;
        Bounds: <b>{lower:.2f} – {upper:.2f}</b> &nbsp;|&nbsp;
        Outliers found: <b>{len(outliers)}</b></div>""", unsafe_allow_html=True)

    fig_box = px.box(f_df, y=outlier_col, color="Post_Type",
        title=f"Box Plot — {outlier_col} by Post Type",
        color_discrete_sequence=px.colors.qualitative.Vivid)
    st.plotly_chart(fig_box, use_container_width=True)


# ── TAB 7: RECOMMENDATIONS ───────────────
with tab7:
    st.subheader("Automated Strategy Recommendations")

    best_hour = int(f_df.groupby("Hour_Posted")["ER_Percentage"].mean().idxmax())
    best_day = f_df.groupby("Day_of_Week")["ER_Percentage"].mean().idxmax()
    best_type = sql.group_by_mean("Post_Type", "ER_Percentage").iloc[0]["Post_Type"]
    worst_type = sql.group_by_mean("Post_Type", "ER_Percentage").iloc[-1]["Post_Type"]
    high_er_rows = f_df[f_df["ER_Band"] == "High"]
    avg_hashtags = int(high_er_rows["Hashtag_Count"].mean()) if not high_er_rows.empty else 10
    top_posts = sql.top_n("Virality_Score", 5)
    avg_caption_top = int(top_posts["Caption_Length"].mean())

    col_a, col_b = st.columns(2)
    with col_a:
        st.success(f"""
**Content Strategy**
- Best performing format: **{best_type}**
- Underperforming format: **{worst_type}** — consider reducing or rethinking
- Top 5 viral posts had avg caption length of **{avg_caption_top} characters**
        """)
        st.info(f"""
**Optimal Posting Schedule**
- Best day: **{best_day}**
- Best hour: **{best_hour}:00**
- Focus scheduling around this window for maximum organic reach
        """)
    with col_b:
        st.warning(f"""
**Hashtag Strategy**
- High-engagement posts use avg **{avg_hashtags} hashtags**
- Avoid going over 30 — Instagram may reduce reach for hashtag stuffing
- Mix niche + broad hashtags for best results
        """)
        st.error(f"""
**Virality Triggers (from top posts)**
- Shares + Saves are the strongest virality drivers
- Prioritize content that users want to **save or send** — tutorials, tips, aesthetics
- Comments boost algorithmic reach — add CTAs in captions
        """)

    st.markdown("#### 30-Day Action Plan")
    action_data = {
        "Week": ["Week 1","Week 2","Week 3","Week 4"],
        "Focus": [
            f"Audit all {worst_type} posts, replace with {best_type}",
            f"Post 3x {best_type} on {best_day}s at {best_hour}:00",
            "Run A/B test: short vs long captions",
            "Review saves/shares — double down on top formats",
        ],
        "Target Metric": ["ER%","Reach","Caption ER%","Virality Score"],
    }
    st.dataframe(pd.DataFrame(action_data), use_container_width=True)


# ── TAB 8: RAW DATA ──────────────────────
with tab8:
    st.subheader("Processed Data Records")
    st.dataframe(f_df, use_container_width=True)


# MODULE 8: EXPORT
st.sidebar.markdown("---")
st.sidebar.subheader("Export")

csv_output = f_df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(label="Download CSV", data=csv_output,
    file_name=f"instaIntel_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

summary_data = {
    "Metric": ["Total Records","Total Reach","Avg ER%","Avg Virality","Best Post Type","Best Posting Day"],
    "Value": [len(f_df), f"{f_df['Reach'].sum():,}", f"{f_df['ER_Percentage'].mean():.2f}%",
        f"{f_df['Virality_Score'].mean():.2f}", best_type, best_day],
}
summary_csv = pd.DataFrame(summary_data).to_csv(index=False).encode("utf-8")
st.sidebar.download_button(label="Download Summary Report", data=summary_csv,
    file_name=f"summary_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

st.markdown("---")
st.caption(f"© 2026 {config.APP_TITLE} | {config.DEVELOPER_NAME} | Data Analytics Industrial Training")
