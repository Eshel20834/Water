import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from model import (
    SECTORS, load_water_dataset, evaluate_classifiers,
    evaluate_regressors, project_sectors_and_demand
)

st.set_page_config(
    page_title="HydroCast | Future Water Demand",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.hero {background:linear-gradient(120deg,#063970,#087eae,#48cae4);
padding:28px 32px;border-radius:16px;color:white;margin-bottom:18px}
.hero h1{font-size:2.1rem;margin:0}.hero p{font-size:1rem;margin:8px 0 0}
div[data-testid="stMetric"]{background:#effaff;border:1px solid #ccecf7;
padding:12px;border-radius:12px}
</style>
<div class="hero">
<h1>💧 HydroCast: Sector Water Demand Intelligence</h1>
<p>Descriptive analytics • Classification • Regression • Model evaluation • Five-year projections</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📂 Dataset")
    uploaded = st.file_uploader("Upload your cleaned water-demand CSV", type=["csv"])
    st.divider()
    st.header("⚙️ Projection settings")
    target_year = st.slider("Target year", 2025, 2045, 2029)
    scenario = st.selectbox(
        "Scenario",
        ["Baseline Trend (1.00×)", "Water Conservation (0.85×)", "Rapid Expansion (1.25×)"]
    )
    multiplier = {
        "Baseline Trend (1.00×)": 1.0,
        "Water Conservation (0.85×)": 0.85,
        "Rapid Expansion (1.25×)": 1.25,
    }[scenario]

try:
    df = load_water_dataset(uploaded)
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.info(
        "Upload the cleaned CSV using the sidebar, or place "
        "'Projecting Future Water Deamand(cleaned).csv' in the same folder as app.py."
    )
    st.stop()

class_metrics, class_details = evaluate_classifiers(df)
reg_metrics, reg_details = evaluate_regressors(df)
projection = project_sectors_and_demand(
    df, 2025, max(target_year, 2029), multiplier
)
selected_row = projection.loc[projection["Year"] == target_year].iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Historical records", f"{len(df):,}")
m2.metric("Years covered", f"{int(df.Year.min())}–{int(df.Year.max())}")
m3.metric(f"Projected sector total ({target_year})", f"{selected_row['Projected_Sector_Sum']:,.2f}")
m4.metric("Predicted demand class", selected_row["Demand_Status"])

tabs = st.tabs([
    "📊 Descriptive Analytics",
    "🔮 Future Demand Prediction",
    "🧠 Classification Models",
    "📉 Regression Models",
    "🏆 Model Comparison",
    "📁 Dataset"
])

# 1. DESCRIPTIVE ANALYTICS
with tabs[0]:
    st.header("Descriptive Analytics")
    st.caption("Explore the historical distribution, sector contribution, and relationships in the cleaned dataset.")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    default_measure = "Total_Abstracted" if "Total_Abstracted" in numeric_cols else numeric_cols[0]
    c1, c2, c3 = st.columns(3)
    with c1:
        measure = st.selectbox("Measure for distribution", numeric_cols, index=numeric_cols.index(default_measure))
    with c2:
        sector_for_compare = st.selectbox("Sector comparison", SECTORS)
    with c3:
        chart_year = st.selectbox("Year for sector mix", sorted(df["Year"].dropna().unique()), index=len(sorted(df["Year"].dropna().unique()))-1)

    left, right = st.columns(2)
    with left:
        st.subheader("Histogram")
        fig = px.histogram(df, x=measure, nbins=20, marginal="box", title=f"Distribution of {measure}")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Bar Chart — Average Sector Usage")
        avg = df[SECTORS].mean().rename_axis("Sector").reset_index(name="Average Usage")
        fig = px.bar(avg, x="Sector", y="Average Usage", color="Sector", title="Average Water Usage by Sector")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Pie Chart — Sector Contribution")
        mix = df.loc[df["Year"] == chart_year, SECTORS].sum().rename_axis("Sector").reset_index(name="Usage")
        fig = px.pie(mix, names="Sector", values="Usage", hole=0.35, title=f"Sector mix in {int(chart_year)}")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Scatter Plot — Sector vs Total Abstracted")
        fig = px.scatter(
            df, x=sector_for_compare, y="Total_Abstracted", color="Year",
            hover_data=["Year"], title=f"{sector_for_compare} vs Total Abstracted"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Line Chart — Historical Sector Trends")
    annual = df.groupby("Year")[SECTORS].mean().reset_index()
    chosen = st.multiselect("Sectors to display", SECTORS, default=SECTORS)
    if chosen:
        long = annual.melt(id_vars="Year", value_vars=chosen, var_name="Sector", value_name="Average Usage")
        fig = px.line(long, x="Year", y="Average Usage", color="Sector", markers=True)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Correlation Heatmap")
    corr = df[SECTORS + ["Total_Abstracted"]].corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

# 2. PREDICTION
with tabs[1]:
    st.header("Five-Year Future Water Demand Prediction")
    st.caption("Sector projections use linear regression trends by year. Demand category and probability use the Random Forest classifier.")
    st.write(f"Selected scenario: **{scenario}**")
    fig = px.line(
        projection, x="Year", y=SECTORS, markers=True,
        title="Projected Water Usage by Sector"
    )
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(projection, x="Year", y="Projected_Sector_Sum", title="Projected Total Across Sectors")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(projection, x="Year", y="High_Demand_Prob", markers=True,
                      title="Random Forest High-Demand Probability (%)")
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(projection, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download five-year prediction CSV",
                       projection.to_csv(index=False).encode("utf-8"),
                       "hydrocast_five_year_prediction.csv", "text/csv")

# 3. CLASSIFICATION
with tabs[2]:
    st.header("Classification Model Evaluation")
    st.caption("Target: High Demand when Total_Abstracted is above the dataset median; otherwise Low Demand.")
    selected_classifier = st.selectbox("Choose classifier", list(class_details.keys()))
    result = class_details[selected_classifier]
    st.subheader(f"Confusion Matrix — {selected_classifier}")
    cm = result["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=["Actual Low", "Actual High"], columns=["Predicted Low", "Predicted High"])
    fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("ROC Curve")
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=result["fpr"], y=result["tpr"], mode="lines",
                                 name=f"AUC = {result['auc']:.3f}"))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No-skill baseline",
                                 line=dict(dash="dash")))
    roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
                          title=f"ROC Curve — {selected_classifier}")
    st.plotly_chart(roc_fig, use_container_width=True)
    st.write("**Classification metrics**")
    st.dataframe(class_metrics, use_container_width=True, hide_index=True)

# 4. REGRESSION
with tabs[3]:
    st.header("Regression Model Evaluation")
    st.caption("Target: predict Total_Abstracted using the five sector measurements.")
    selected_regressor = st.selectbox("Choose regression algorithm", list(reg_details.keys()))
    result = reg_details[selected_regressor]
    actual = result["actual"]
    predicted = result["predicted"]
    fig = px.scatter(x=actual, y=predicted, labels={"x": "Actual Total Abstracted", "y": "Predicted Total Abstracted"},
                     title=f"Actual vs Predicted — {selected_regressor}")
    lo = float(min(np.min(actual), np.min(predicted)))
    hi = float(max(np.max(actual), np.max(predicted)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal prediction", line=dict(dash="dash")))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(reg_metrics, use_container_width=True, hide_index=True)

# 5. COMPARISON
with tabs[4]:
    st.header("Model Comparison Tables")
    st.subheader("Four Classification Algorithms")
    st.dataframe(class_metrics.sort_values("F1-Score (%)", ascending=False),
                 use_container_width=True, hide_index=True)
    best_cls = class_metrics.sort_values("F1-Score (%)", ascending=False).iloc[0]
    st.success(f"Highest F1-score in this run: {best_cls['Model']} ({best_cls['F1-Score (%)']:.2f}%).")
    st.subheader("Four Regression Algorithms")
    st.dataframe(reg_metrics.sort_values("RMSE"),
                 use_container_width=True, hide_index=True)
    best_reg = reg_metrics.sort_values("RMSE").iloc[0]
    st.success(f"Lowest RMSE in this run: {best_reg['Model']} ({best_reg['RMSE']:,.2f}).")
    st.download_button("⬇️ Download classification comparison",
                       class_metrics.to_csv(index=False).encode("utf-8"),
                       "classification_model_comparison.csv", "text/csv")
    st.download_button("⬇️ Download regression comparison",
                       reg_metrics.to_csv(index=False).encode("utf-8"),
                       "regression_model_comparison.csv", "text/csv")

# 6. DATASET
with tabs[5]:
    st.header("Cleaned Historical Dataset")
    st.write("Preview")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.write("Descriptive statistics")
    st.dataframe(df.describe().T, use_container_width=True)
    st.download_button("⬇️ Download loaded dataset",
                       df.to_csv(index=False).encode("utf-8"),
                       "hydrocast_cleaned_dataset.csv", "text/csv")
