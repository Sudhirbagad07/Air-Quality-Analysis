import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Air Quality Dashboard", layout="wide", page_icon="🌫️")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load():
    clean   = pd.read_csv("powerbi_data/air_quality_cleaned.csv", parse_dates=["DateTime"])
    hourly  = pd.read_csv("powerbi_data/hourly_averages.csv")
    monthly = pd.read_csv("powerbi_data/monthly_averages.csv")
    seasonal= pd.read_csv("powerbi_data/seasonal_averages.csv")
    corr    = pd.read_csv("powerbi_data/correlation_matrix.csv")
    missing = pd.read_csv("powerbi_data/missing_values.csv")
    preds   = pd.read_csv("powerbi_data/actual_vs_predicted.csv")
    fimp    = pd.read_csv("powerbi_data/feature_importance.csv")
    metrics = pd.read_csv("powerbi_data/model_metrics.csv")
    kpis    = pd.read_csv("powerbi_data/kpi_summary.csv")
    return clean, hourly, monthly, seasonal, corr, missing, preds, fimp, metrics, kpis

clean, hourly, monthly, seasonal, corr, missing, preds, fimp, metrics, kpis = load()

SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🌫️ Air Quality Analysis Dashboard")
st.markdown("**UCI Air Quality Dataset · Italian road-level sensors · Mar 2004 – May 2004**")
st.divider()

# ── KPI row ───────────────────────────────────────────────────────────────────
kpi_map = dict(zip(kpis["KPI"], kpis["Value"]))
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Avg CO (mg/m³)",    kpi_map.get("Avg CO (mg/m³)", "—"))
c2.metric("Max CO (mg/m³)",    kpi_map.get("Max CO (mg/m³)", "—"))
c3.metric("Avg NOx (ppb)",     kpi_map.get("Avg NOx (ppb)", "—"))
c4.metric("Avg NO₂ (µg/m³)",  kpi_map.get("Avg NO2 (µg/m³)", "—"))
c5.metric("Avg Temp (°C)",     kpi_map.get("Avg Temperature (°C)", "—"))
c6.metric("Model R² (%)",      f"{kpi_map.get('Model R² (%)', 0):.1f}%")

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📈 Trends", "🔬 Pollution Analysis", "🗂️ Data Quality", "🤖 ML Model"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — TRENDS
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(
            hourly, x="Hour", y=["CO(GT)", "NOx(GT)", "NO2(GT)"],
            title="Average Pollutant Levels by Hour of Day",
            labels={"value": "Concentration", "variable": "Pollutant"},
            markers=True,
            color_discrete_sequence=["#EF553B", "#636EFA", "#00CC96"]
        )
        fig.update_layout(xaxis=dict(tickmode="linear", dtick=2), height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            monthly, x="Month_Name", y="CO(GT)",
            title="Average CO by Month",
            color="CO(GT)",
            color_continuous_scale="Reds",
            labels={"CO(GT)": "Avg CO (mg/m³)", "Month_Name": "Month"}
        )
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig3 = px.bar(
            seasonal, x="Season", y=["CO(GT)", "NOx(GT)", "NO2(GT)"],
            barmode="group",
            title="Pollutant Levels by Season",
            category_orders={"Season": SEASON_ORDER},
            color_discrete_sequence=["#EF553B", "#636EFA", "#00CC96"],
            labels={"value": "Concentration", "variable": "Pollutant"}
        )
        fig3.update_layout(height=380)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.line(
            monthly, x="Month_Name", y="T",
            title="Average Temperature by Month",
            markers=True,
            labels={"T": "Temperature (°C)", "Month_Name": "Month"},
            color_discrete_sequence=["#FF7F0E"]
        )
        fig4.update_layout(height=380)
        st.plotly_chart(fig4, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — POLLUTION ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig5 = px.scatter(
            clean, x="NOx(GT)", y="CO(GT)", color="Season",
            title="CO vs NOx — Colored by Season",
            category_orders={"Season": SEASON_ORDER},
            opacity=0.6,
            labels={"NOx(GT)": "NOx (ppb)", "CO(GT)": "CO (mg/m³)"}
        )
        fig5.update_layout(height=400)
        st.plotly_chart(fig5, use_container_width=True)

    with col2:
        # Heatmap from long-form correlation
        pivot = corr.pivot(index="Variable_A", columns="Variable_B", values="Correlation")
        fig6 = px.imshow(
            pivot,
            title="Correlation Matrix",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            text_auto=".2f",
            aspect="auto"
        )
        fig6.update_layout(height=400)
        st.plotly_chart(fig6, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig7 = px.scatter(
            clean, x="T", y="CO(GT)", color="RH",
            title="CO vs Temperature (color = Humidity)",
            color_continuous_scale="Blues",
            opacity=0.6,
            labels={"T": "Temperature (°C)", "CO(GT)": "CO (mg/m³)", "RH": "Humidity (%)"}
        )
        fig7.update_layout(height=380)
        st.plotly_chart(fig7, use_container_width=True)

    with col4:
        fig8 = px.box(
            clean, x="Season", y="CO(GT)",
            title="CO Distribution by Season",
            category_orders={"Season": SEASON_ORDER},
            color="Season",
            labels={"CO(GT)": "CO (mg/m³)"}
        )
        fig8.update_layout(height=380)
        st.plotly_chart(fig8, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — DATA QUALITY
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    col1, col2 = st.columns(2)

    with col1:
        fig9 = px.bar(
            missing.sort_values("Missing_Count", ascending=True),
            x="Missing_Count", y="Column",
            orientation="h",
            title="Missing Values per Column (encoded as -200)",
            color="Missing_Pct",
            color_continuous_scale="Oranges",
            labels={"Missing_Count": "Count of -200 values", "Missing_Pct": "Missing %"}
        )
        fig9.update_layout(height=450)
        st.plotly_chart(fig9, use_container_width=True)

    with col2:
        total = missing["Missing_Count"].sum()
        total_cells = missing["Total_Rows"].iloc[0] * len(missing)
        pie_data = pd.DataFrame({
            "Status": ["Clean Data", "Missing (-200)"],
            "Count": [total_cells - total, total]
        })
        fig10 = px.pie(
            pie_data, names="Status", values="Count",
            title="Overall Data Quality",
            color_discrete_sequence=["#00CC96", "#EF553B"],
            hole=0.4
        )
        fig10.update_layout(height=450)
        st.plotly_chart(fig10, use_container_width=True)

    st.subheader("Missing Value Summary Table")
    st.dataframe(
        missing.style.background_gradient(subset=["Missing_Pct"], cmap="Oranges"),
        use_container_width=True
    )

# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — ML MODEL
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    # Metrics row
    m = dict(zip(metrics["Metric"], metrics["Value"]))
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("R² Score", f"{float(m.get('R² Score', 0))*100:.1f}%")
    m2.metric("MAE",  f"{float(m.get('MAE', 0)):.4f}")
    m3.metric("RMSE", f"{float(m.get('RMSE', 0)):.4f}")
    m4.metric("Train Rows", int(float(m.get("Train Rows", 0))))
    m5.metric("Test Rows",  int(float(m.get("Test Rows", 0))))

    col1, col2 = st.columns(2)

    with col1:
        fig11 = px.scatter(
            preds, x="Actual_CO", y="Predicted_CO",
            title="Actual vs Predicted CO (Random Forest)",
            opacity=0.6,
            labels={"Actual_CO": "Actual CO (mg/m³)", "Predicted_CO": "Predicted CO (mg/m³)"},
            color_discrete_sequence=["#636EFA"]
        )
        # Perfect prediction line
        mn = preds[["Actual_CO", "Predicted_CO"]].min().min()
        mx = preds[["Actual_CO", "Predicted_CO"]].max().max()
        fig11.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                        line=dict(color="red", dash="dash"))
        fig11.update_layout(height=400)
        st.plotly_chart(fig11, use_container_width=True)

    with col2:
        fig12 = px.bar(
            fimp.sort_values("Importance"),
            x="Importance", y="Feature",
            orientation="h",
            title="Feature Importance (Random Forest)",
            color="Importance",
            color_continuous_scale="Blues",
            labels={"Importance": "Importance Score"}
        )
        fig12.update_layout(height=400)
        st.plotly_chart(fig12, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig13 = px.histogram(
            preds, x="Residual",
            title="Residual Distribution",
            nbins=30,
            color_discrete_sequence=["#00CC96"],
            labels={"Residual": "Prediction Error (Actual - Predicted)"}
        )
        fig13.update_layout(height=350)
        st.plotly_chart(fig13, use_container_width=True)

    with col4:
        fig14 = px.scatter(
            preds, x="Predicted_CO", y="Residual",
            title="Residual vs Predicted",
            opacity=0.6,
            color_discrete_sequence=["#FF7F0E"],
            labels={"Predicted_CO": "Predicted CO", "Residual": "Residual"}
        )
        fig14.add_hline(y=0, line_dash="dash", line_color="red")
        fig14.update_layout(height=350)
        st.plotly_chart(fig14, use_container_width=True)

st.divider()
st.caption("Air Quality Analysis · Random Forest CO Prediction · UCI Dataset (2004)")
