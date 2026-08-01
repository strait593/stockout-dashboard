import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

# Page Config
st.set_page_config(
    page_title="Stockout Risk Intelligence Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { padding: 15px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .stMetric:nth-child(1) { background-color: #dbeafe; }
    .stMetric:nth-child(2) { background-color: #fce7f3; }
    .stMetric:nth-child(3) { background-color: #dcfce7; }
    .stMetric:nth-child(4) { background-color: #fef3c7; }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 1. DATA LOADING & FEATURE ENGINEERING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('inventory_demand_stockout_risk.csv')
    
    # Feature Engineering
    df['days_of_supply'] = (df['current_stock'] / df['daily_demand']).round(2)
    df['lead_time_coverage'] = (df['days_of_supply'] / df['lead_time_days']).round(2)
    df['suggested_reorder_qty'] = np.maximum(0, (df['daily_demand'] * df['lead_time_days']) - df['current_stock'])
    
    return df

@st.cache_resource
def train_predictive_model(df):
    data = df.copy()
    data['promotion_active_num'] = (data['promotion_active'] == 'Yes').astype(int)
    data['weather_impact_num'] = data['weather_impact'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    features = ['current_stock', 'daily_demand', 'lead_time_days', 
                'supplier_reliability_score', 'promotion_active_num', 'weather_impact_num']
    target = (data['stockout_risk'] == 'Yes').astype(int)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(data[features], target)
    
    return rf, features

df = load_data()
rf_model, feature_names = train_predictive_model(df)

# -----------------------------------------------------------------------------
# 2. SIDEBAR FILTERS
# -----------------------------------------------------------------------------
st.sidebar.title("🔍 Operational Filters")

stores = ['All'] + sorted(df['store_id'].unique().tolist())
selected_store = st.sidebar.selectbox("Select Store ID", stores)

risk_filter = st.sidebar.multiselect("Stockout Risk Level", options=['Yes', 'No'], default=['Yes', 'No'])

weather_filter = st.sidebar.multiselect("Weather Impact", options=['Low', 'Medium', 'High'], default=['Low', 'Medium', 'High'])

promo_filter = st.sidebar.radio("Promotion Active", options=['All', 'Yes', 'No'], index=0)

# Filter Application
filtered_df = df.copy()
if selected_store != 'All':
    filtered_df = filtered_df[filtered_df['store_id'] == selected_store]
if risk_filter:
    filtered_df = filtered_df[filtered_df['stockout_risk'].isin(risk_filter)]
if weather_filter:
    filtered_df = filtered_df[filtered_df['weather_impact'].isin(weather_filter)]
if promo_filter != 'All':
    filtered_df = filtered_df[filtered_df['promotion_active'] == promo_filter]

# -----------------------------------------------------------------------------
# 3. HEADER & TOP KPI METRICS
# -----------------------------------------------------------------------------
st.title("📦 Inventory Stockout Risk Dashboard")
st.markdown("Real-time monitoring, predictive ML risk scoring, and automated reorder analytics.")

col1, col2, col3, col4 = st.columns(4)

total_items = len(filtered_df)
high_risk_count = len(filtered_df[filtered_df['stockout_risk'] == 'Yes'])
pct_high_risk = (high_risk_count / total_items * 100) if total_items > 0 else 0
avg_supply_days = filtered_df['days_of_supply'].mean() if total_items > 0 else 0
total_reorder_units = filtered_df[filtered_df['stockout_risk'] == 'Yes']['suggested_reorder_qty'].sum()

col1.metric("Total Items Monitored", f"{total_items:,}")
col2.metric("High Stockout Risk SKUs", f"{high_risk_count:,}", f"{pct_high_risk:.1f}% Risk Rate", delta_color="inverse")
col3.metric("Avg Days of Supply", f"{avg_supply_days:.1f} Days")
col4.metric("Recommended Reorder Units", f"{int(total_reorder_units):,} Units")

st.divider()

# -----------------------------------------------------------------------------
# 4. VISUAL ANALYTICS SECTION
# -----------------------------------------------------------------------------
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("📊 Stockout Risk by Store Location")
    store_risk = filtered_df.groupby(['store_id', 'stockout_risk']).size().reset_index(name='count')
    fig_store = px.bar(
        store_risk, x='store_id', y='count', color='stockout_risk',
        color_discrete_map={'Yes': '#e53e3e', 'No': '#3182ce'},
        title="Stockout Risk Count Across Stores",
        labels={'count': 'SKU Count', 'store_id': 'Store ID', 'stockout_risk': 'At Risk?'},
        barmode='stack'
    )
    st.plotly_chart(fig_store, use_container_width=True)

with row1_col2:
    st.subheader("🎯 Stock vs. Daily Demand Scatter")
    fig_scatter = px.scatter(
        filtered_df, 
        x='daily_demand', 
        y='current_stock', 
        color='stockout_risk',
        size='lead_time_days',
        hover_data=['product_id', 'days_of_supply', 'supplier_reliability_score'],
        color_discrete_map={'Yes': '#e53e3e', 'No': '#3182ce'},
        title="Stock vs Demand (Bubble Size = Lead Time Days)"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.subheader("🌦️ Impact of Weather & Promotions")
    wp_df = filtered_df.groupby(['weather_impact', 'promotion_active', 'stockout_risk']).size().reset_index(name='count')
    fig_wp = px.sunburst(
        wp_df, path=['weather_impact', 'promotion_active', 'stockout_risk'], values='count',
        color='stockout_risk', color_discrete_map={'Yes': '#e53e3e', 'No': '#3182ce', '(?pad)': '#cbd5e0'}
    )
    st.plotly_chart(fig_wp, use_container_width=True)

with row2_col2:
    st.subheader("🤖 Feature Importance Breakdown")
    importance = pd.DataFrame({
        'Feature': ['Current Stock', 'Daily Demand', 'Lead Time Days', 'Supplier Reliability', 'Promotion Active', 'Weather Impact'],
        'Importance': rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=True)
    
    fig_imp = px.bar(importance, x='Importance', y='Feature', orientation='h', title="Random Forest Drivers of Stockout")
    st.plotly_chart(fig_imp, use_container_width=True)

# -----------------------------------------------------------------------------
# 5. INTERACTIVE SIMULATOR & ACTIONABLE INVENTORY TABLE
# -----------------------------------------------------------------------------
st.divider()
st.subheader("🔮 Interactive Single SKU Risk Predictor")

with st.expander("Run What-If Scenario for a New Product"):
    sim_c1, sim_c2, sim_c3 = st.columns(3)
    input_stock = sim_c1.number_input("Current Stock", min_value=0, max_value=1000, value=50)
    input_demand = sim_c2.number_input("Daily Demand", min_value=1, max_value=500, value=80)
    input_lead = sim_c3.number_input("Lead Time (Days)", min_value=1, max_value=30, value=7)
    
    sim_c4, sim_c5, sim_c6 = st.columns(3)
    input_rel = sim_c4.slider("Supplier Reliability Score", 50, 100, 75)
    input_promo = sim_c5.selectbox("Promotion Active?", ["No", "Yes"])
    input_weather = sim_c6.selectbox("Weather Impact", ["Low", "Medium", "High"])
    
    p_num = 1 if input_promo == "Yes" else 0
    w_num = {'Low': 0, 'Medium': 1, 'High': 2}[input_weather]
    
    sample_feat = np.array([[input_stock, input_demand, input_lead, input_rel, p_num, w_num]])
    prob = rf_model.predict_proba(sample_feat)[0][1] * 100
    
    st.markdown(f"**Predicted Stockout Risk Probability:** `{prob:.1f}%`")
    if prob >= 50:
        st.error("⚠️ HIGH RISK: Immediate reorder recommended!")
    else:
        st.success("✅ LOW RISK: Stock level sufficient.")

st.divider()
st.subheader("📑 High-Risk Reorder Priority Queue")

high_risk_df = filtered_df[filtered_df['stockout_risk'] == 'Yes'].sort_values(by='days_of_supply', ascending=True)

st.dataframe(
    high_risk_df[['product_id', 'store_id', 'current_stock', 'daily_demand', 'days_of_supply', 'lead_time_days', 'supplier_reliability_score', 'suggested_reorder_qty']],
    use_container_width=True,
    hide_index=True
)

# CSV Export Button
csv_data = high_risk_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download High-Risk Action Report (CSV)",
    data=csv_data,
    file_name="high_risk_stockout_reorder_report.csv",
    mime="text/csv"
)