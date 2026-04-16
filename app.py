"""
Dynamic Pricing Engine — Streamlit Dashboard
5 pages: Overview | Demand Explorer | Live Optimizer | Revenue Impact | Model Insights

Run after executing dynamic_pricing.ipynb to generate models/ artifacts.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dynamic Pricing Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
TRUE_ELASTICITY = {
    "Electronics": 1.8, "Apparel": 2.3, "Home & Kitchen": 1.5,
    "Books": 1.2, "Beauty": 2.0, "Sports": 1.7,
}
SEASONAL_FACTORS = {"Q1": 0.90, "Q2": 0.85, "Q3": 1.05, "Q4": 1.30}
CATEGORIES = list(TRUE_ELASTICITY.keys())
REGIONS    = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai"]
SEASONS    = ["Q1", "Q2", "Q3", "Q4"]

# ── Helpers ───────────────────────────────────────────────────────────────────
def analytic_demand(price: float, context: dict) -> float:
    base_price   = context["base_price"]
    base_demand  = context.get("base_demand", 30)
    elasticity   = TRUE_ELASTICITY.get(context.get("category", "Electronics"), 1.5)
    seas_factor  = SEASONAL_FACTORS.get(context.get("season", "Q1"), 1.0)
    holiday_mult = 1.35 if context.get("is_holiday", False) else 1.0
    return base_demand * ((price / base_price) ** (-elasticity)) * seas_factor * holiday_mult


def run_optimizer(context, p_min, p_max, unit_cost, margin_floor,
                  competitor_price=None, competitive_threshold=None):
    def neg_rev(p_arr):
        p = float(p_arr[0])
        return -(p * max(analytic_demand(p, context), 0.0))

    min_p = unit_cost * (1 + margin_floor)
    constraints = [{"type": "ineq", "fun": lambda p: float(p[0]) - min_p}]
    if competitor_price and competitive_threshold:
        constraints.append({
            "type": "ineq",
            "fun": lambda p: competitive_threshold - abs(float(p[0]) - competitor_price)
        })

    x0 = context.get("base_price", (p_min + p_max) / 2)
    result = minimize(neg_rev, [x0], method="SLSQP",
                      bounds=[(p_min, p_max)], constraints=constraints,
                      options={"ftol": 1e-9, "maxiter": 500})

    p_star     = float(np.clip(result.x[0], p_min, p_max))
    demand_hat = max(analytic_demand(p_star, context), 0.0)
    rev_star   = p_star * demand_hat
    p_static   = context.get("base_price", x0)
    rev_static = p_static * max(analytic_demand(p_static, context), 0.0)
    lift       = (rev_star - rev_static) / rev_static * 100 if rev_static > 0 else 0.0

    return {
        "p_star": round(p_star, 2),
        "demand_hat": round(demand_hat, 2),
        "revenue_star": round(rev_star, 2),
        "revenue_static": round(rev_static, 2),
        "revenue_lift_pct": round(lift, 2),
        "converged": result.success,
    }

# ── Data loaders ─────────────────────────────────────────────────────────────
@st.cache_data
def load_raw_data():
    path = "data/synthetic_ecommerce.csv"
    if not os.path.exists(path):
        st.error("Dataset not found. Check data/synthetic_ecommerce.csv.")
        st.stop()
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data
def load_analysis():
    path = "models/analysis_results.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics():
    path = "models/metrics.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_shap():
    path = "models/xgb_shap_values.npy"
    feat_path = "models/feature_cols.pkl"
    if not os.path.exists(path) or not os.path.exists(feat_path):
        return None, None
    shap_vals = np.load(path)
    with open(feat_path, "rb") as f:
        feats = pickle.load(f)
    return shap_vals, feats


# ── Load ──────────────────────────────────────────────────────────────────────
df       = load_raw_data()
analysis = load_analysis()
metrics  = load_metrics()
shap_values, feature_cols = load_shap()

MODELS_TRAINED = analysis is not None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Dynamic Pricing Engine")
    st.caption("B.Tech Honors | Syed Muaaz | RCOEM 2027")
    st.divider()

    if not MODELS_TRAINED:
        st.warning("Models not trained yet.\nRun `dynamic_pricing.ipynb` first.")
    else:
        st.success("Models loaded.")

    page = st.radio("Navigate", [
        "Overview", "Demand Explorer",
        "Live Price Optimizer", "Revenue Impact", 
    ])


# ════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("Dynamic Pricing — Overview")

    if MODELS_TRAINED:
        a = analysis
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Static Revenue",  f"₹{a['total_static']:,.0f}")
        c2.metric("Dynamic Revenue", f"₹{a['total_dynamic']:,.0f}",
                  f"+{a['lift_vs_static']:.1f}%")
        c3.metric("Discount Revenue", f"₹{a['total_discount']:,.0f}",
                  f"{(a['total_discount']-a['total_static'])/a['total_static']*100:+.1f}%")
        c4.metric("SKUs", "200", "6 categories")

        st.divider()

        # Revenue timeline
        sample = a["sample"]
        daily = sample.groupby("date")[["rev_static","rev_dynamic"]].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily["date"], y=daily["rev_static"],
                                 mode="lines", name="Static", line=dict(color="#636EFA")))
        fig.add_trace(go.Scatter(x=daily["date"], y=daily["rev_dynamic"],
                                 mode="lines", name="Dynamic", line=dict(color="#EF553B")))
        fig.update_layout(title="Revenue Timeline: Static vs Dynamic",
                          xaxis_title="Date", yaxis_title="Revenue (₹)", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        # Category summary
        st.subheader("Category Summary")
        cat_df = a["category_summary"].reset_index().copy()
        cat_df.columns = ["Category", "Static Revenue", "Dynamic Revenue", "Lift %"]
        cat_df["Static Revenue"]  = cat_df["Static Revenue"].map("₹{:,.0f}".format)
        cat_df["Dynamic Revenue"] = cat_df["Dynamic Revenue"].map("₹{:,.0f}".format)
        cat_df["Lift %"]          = cat_df["Lift %"].map("{:.1f}%".format)
        st.dataframe(cat_df, use_container_width=True, hide_index=True)

        # Top 3
        top3 = a["category_summary"].nlargest(3, "lift_pct")
        st.subheader("Top 3 Revenue Lift Categories")
        for i, (cat, row) in enumerate(top3.iterrows(), 1):
            st.write(f"**{i}. {cat}** — {row['lift_pct']:.1f}% lift")
    else:
        st.info("Train models via `dynamic_pricing.ipynb` to see revenue analysis.")

        st.subheader("Dataset Preview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Date Range", f"{df.date.min().date()} → {df.date.max().date()}")
        c3.metric("SKUs", str(df.product_id.nunique()))
        st.dataframe(df.head(10), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 2 — DEMAND EXPLORER
# ════════════════════════════════════════════════════════════════════════
elif page == "Demand Explorer":
    st.title("Demand Explorer")

    sku_list = sorted(df["product_id"].unique().tolist())
    selected = st.selectbox("Select SKU (product_id)", sku_list)

    sku_df   = df[df["product_id"] == selected].sort_values("date").copy()
    category = sku_df["category"].iloc[0]
    base_p   = sku_df["base_price"].iloc[0]
    elasticity = TRUE_ELASTICITY.get(category, 1.5)

    c1, c2 = st.columns(2)

    # Log-log elasticity curve
    prices  = np.linspace(base_p * 0.4, base_p * 1.8, 200)
    b_demand = max(sku_df["units_sold"].mean(), 5)
    demands = b_demand * (prices / base_p) ** (-elasticity)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.log(prices), y=np.log(demands),
                             mode="lines", name="Model Curve", line=dict(color="#EF553B")))
    fig.add_trace(go.Scatter(x=np.log(sku_df["actual_price"]),
                             y=np.log(sku_df["units_sold"].clip(lower=1)),
                             mode="markers", name="Observed", opacity=0.4,
                             marker=dict(size=4, color="#636EFA")))
    fig.update_layout(title=f"Log-Log Price–Demand: SKU {selected} ({category})",
                      xaxis_title="log(Price)", yaxis_title="log(Demand)")
    c1.plotly_chart(fig, use_container_width=True)

    # Rolling demand trend
    sku_df["rolling_7d"] = sku_df["units_sold"].rolling(7, min_periods=1).mean()
    fig2 = px.line(sku_df, x="date", y=["units_sold","rolling_7d"],
                   title=f"Demand Trend: SKU {selected}",
                   labels={"value": "Units Sold", "variable": "Series"})
    c2.plotly_chart(fig2, use_container_width=True)

    # Feature correlations
    st.subheader("Feature Correlations with Units Sold")
    num_cols = ["actual_price","discount_pct","marketing_spend","page_views",
                "stock_level","avg_rating","review_count","competitor_price"]
    corr = sku_df[num_cols + ["units_sold"]].corr()["units_sold"].drop("units_sold")
    corr_df = corr.reset_index().sort_values("units_sold")
    corr_df.columns = ["Feature", "Correlation"]
    fig3 = px.bar(corr_df, x="Correlation", y="Feature", orientation="h",
                  color="Correlation", color_continuous_scale="RdBu",
                  title="Feature Correlation with Demand")
    st.plotly_chart(fig3, use_container_width=True)

    # SKU stats
    st.subheader("SKU Statistics")
    st.dataframe(sku_df.describe().T, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 3 — LIVE PRICE OPTIMIZER
# ════════════════════════════════════════════════════════════════════════
elif page == "Live Price Optimizer":
    st.title("Live Price Optimizer")
    st.write("Set context & constraints. SLSQP maximises `Revenue(p) = p × D̂(p, context)`.")

    c1, c2 = st.columns(2)
    with c1:
        category  = st.selectbox("Category", CATEGORIES)
        region    = st.selectbox("Region", REGIONS)
        season    = st.selectbox("Season", SEASONS)
        is_holiday= st.checkbox("Holiday?", value=False)
        base_demand = st.slider("Base demand (units/day)", 5, 200, 30)

    with c2:
        base_price   = st.number_input("Base Price (₹)", value=5000.0, min_value=1.0, step=100.0)
        unit_cost    = st.number_input("Unit Cost (₹)", value=2000.0, min_value=1.0, step=100.0)
        p_min        = st.number_input("Min Price (₹)", value=float(unit_cost * 1.05), min_value=1.0, step=100.0)
        p_max        = st.number_input("Max Price (₹)", value=float(base_price * 2.0), min_value=float(p_min + 1), step=100.0)
        margin_floor = st.slider("Min Margin Floor", 0.05, 0.50, 0.10, 0.01)
        comp_price   = st.number_input("Competitor Price (₹)", value=float(base_price * 1.05), step=100.0)
        comp_thresh  = st.number_input("Competitive Threshold (₹)", value=float(base_price * 0.20), step=50.0)

    if st.button("Run Optimizer", type="primary"):
        context = {
            "product_id":  0,
            "base_price":  base_price,
            "base_demand": base_demand,
            "category":    category,
            "season":      season,
            "is_holiday":  is_holiday,
        }
        res = run_optimizer(context, p_min, p_max, unit_cost, margin_floor,
                            comp_price, comp_thresh)

        status = "Converged" if res["converged"] else "Did not converge"
        st.success(f"Optimal Price: ₹{res['p_star']:,.2f} ({status})")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Optimal Price p*",  f"₹{res['p_star']:,.2f}")
        r2.metric("Expected Demand",   f"{res['demand_hat']:.1f} units")
        r3.metric("Expected Revenue",  f"₹{res['revenue_star']:,.2f}")
        r4.metric("Revenue Lift",      f"{res['revenue_lift_pct']:.1f}%")

        # Revenue curve
        prices_range = np.linspace(p_min, p_max, 300)
        revs = [p * max(analytic_demand(p, context), 0) for p in prices_range]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=prices_range, y=revs, mode="lines",
                                 name="Revenue(p)", line=dict(color="#636EFA")))
        fig.add_vline(x=res["p_star"],  line_dash="dash", line_color="red",
                      annotation_text=f"p* = ₹{res['p_star']:,.0f}")
        fig.add_vline(x=base_price, line_dash="dot", line_color="gray",
                      annotation_text=f"base = ₹{base_price:,.0f}")
        fig.update_layout(title="Revenue Curve",
                          xaxis_title="Price (₹)", yaxis_title="Revenue (₹)")
        st.plotly_chart(fig, use_container_width=True)

        # Demand curve
        demands_range = [max(analytic_demand(p, context), 0) for p in prices_range]
        fig2 = px.line(x=prices_range, y=demands_range,
                       labels={"x": "Price (₹)", "y": "Predicted Demand"},
                       title="Demand Curve")
        fig2.add_vline(x=res["p_star"], line_dash="dash", line_color="red")
        st.plotly_chart(fig2, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 4 — REVENUE IMPACT
# ════════════════════════════════════════════════════════════════════════
elif page == "Revenue Impact":
    st.title("Revenue Impact Dashboard")

    if not MODELS_TRAINED:
        st.info("Run `dynamic_pricing.ipynb` first.")
        st.stop()

    a      = analysis
    sample = a["sample"]

    # Bar chart
    cat_df = a["category_summary"].reset_index()
    fig = go.Figure(data=[
        go.Bar(name="Static",  x=cat_df["category"], y=cat_df["rev_static"],  marker_color="#636EFA"),
        go.Bar(name="Dynamic", x=cat_df["category"], y=cat_df["rev_dynamic"], marker_color="#EF553B"),
    ])
    fig.update_layout(barmode="group", title="Revenue by Category: Static vs Dynamic",
                      yaxis_title="Revenue (₹)")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    # Heatmap region × season
    fig_heat = px.imshow(
        a["heatmap_data"],
        title="Revenue Lift % — Region × Season",
        color_continuous_scale="RdYlGn",
        text_auto=".1f",
        labels=dict(color="Lift %"),
    )
    c1.plotly_chart(fig_heat, use_container_width=True)

    # Base vs optimal price scatter
    fig_sc = px.scatter(
        sample, x="base_price", y="p_star", color="category", opacity=0.5,
        title="Base Price vs Optimal Price",
        labels={"base_price": "Base Price (₹)", "p_star": "Optimal Price (₹)"},
        trendline="ols",
    )
    fig_sc.add_shape(type="line",
        x0=sample["base_price"].min(), y0=sample["base_price"].min(),
        x1=sample["base_price"].max(), y1=sample["base_price"].max(),
        line=dict(color="gray", dash="dash"))
    c2.plotly_chart(fig_sc, use_container_width=True)

    # Elasticity validation
    st.subheader("Elasticity Validation")
    st.caption("Partial regression removes confounder bias (marketing, page views, seasonality). Error vs naive OLS shown for comparison.")
    ev = a["elasticity_validation"]
    style_cols = ["error_pct"] if "error_pct" in ev.columns else []
    st.dataframe(
        ev.style.background_gradient(subset=style_cols, cmap="RdYlGn_r") if style_cols else ev,
        use_container_width=True, hide_index=True
    )

    # Seasonal & regional tables
    col1, col2 = st.columns(2)
    col1.subheader("Seasonal Lift")
    col1.dataframe(a["season_summary"].round(2), use_container_width=True)
    col2.subheader("Regional Lift")
    col2.dataframe(a["region_summary"].round(2), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL INSIGHTS
# ════════════════════════════════════════════════════════════════════════
# elif page == "Model Insights":
#     st.title("Model Insights")

#     # # Metrics table
#     # st.subheader("Model Performance")
#     # if metrics:
#     #     met_df = pd.DataFrame(metrics)
#     #     st.dataframe(met_df.round(4).style.highlight_min(subset=["rmse","mae"], color="#c6efce")
#     #                                      .highlight_max(subset=["r2"],          color="#c6efce"),
#     #                  use_container_width=True, hide_index=True)
#     # else:
#     #     targets = pd.DataFrame([
#     #         {"Model": "XGBoost",  "RMSE Target": "< 12", "R² Target": "> 0.82"},
#     #         {"Model": "LightGBM", "RMSE Target": "< 13", "R² Target": "> 0.80"},
#     #         {"Model": "Ensemble", "RMSE Target": "< 10", "R² Target": "> 0.87"},
#     #     ])
#     #     st.dataframe(targets, use_container_width=True, hide_index=True)
#     #     st.info("Train models to see actual metrics.")

#     # SHAP
#     if shap_values is not None and feature_cols is not None:
#         st.subheader("SHAP Feature Importance (XGBoost)")
#         mean_shap = np.abs(shap_values).mean(axis=0)
#         shap_df = pd.DataFrame({"feature": feature_cols, "importance": mean_shap})
#         shap_df = shap_df.nlargest(15, "importance").sort_values("importance")
#         fig_sh = px.bar(shap_df, x="importance", y="feature", orientation="h",
#                         title="Top 15 Features — Mean |SHAP|",
#                         color="importance", color_continuous_scale="Blues")
#         st.plotly_chart(fig_sh, use_container_width=True)
#     else:
#         st.info("SHAP values not found. Run notebook to generate.")

#     # Residuals from analysis sample
#     if MODELS_TRAINED:
#         st.subheader("Revenue Lift Distribution")
#         sample = analysis["sample"]
#         fig_hist = px.histogram(
#             sample, x="lift", color="category", nbins=60, opacity=0.7,
#             title="Revenue Lift % Distribution by Category",
#             labels={"lift": "Revenue Lift %"},
#         )
#         fig_hist.add_vline(x=0, line_dash="dash", line_color="black")
#         st.plotly_chart(fig_hist, use_container_width=True)

#         # Actual vs predicted (using rev_dynamic as proxy)
#         st.subheader("Static vs Dynamic Revenue per Transaction")
#         fig_sc2 = px.scatter(
#             sample.sample(min(1000, len(sample)), random_state=42),
#             x="rev_static", y="rev_dynamic", color="category", opacity=0.5,
#             title="Static Revenue vs Dynamic Revenue per Row",
#             labels={"rev_static": "Static Revenue (₹)", "rev_dynamic": "Dynamic Revenue (₹)"},
#         )
#         fig_sc2.add_shape(type="line",
#             x0=sample["rev_static"].min(), y0=sample["rev_static"].min(),
#             x1=sample["rev_static"].max(), y1=sample["rev_static"].max(),
#             line=dict(color="gray", dash="dash"))
#         st.plotly_chart(fig_sc2, use_container_width=True)
