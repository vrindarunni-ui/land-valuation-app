import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LinearRegression
import os

st.set_page_config(page_title="NH-544 Land Valuation", layout="wide")

# --- 1. CONFIGURATION ---
lu_map = {10: 'Residential', 20: 'Commercial', 30: 'Industrial', 40: 'Institutional', 
          50: 'Open Space', 60: 'Agriculture', 70: 'Forest', 80: 'Transportation'}
ALL_LU_CODES = [10, 20, 30, 40, 50, 60, 70, 80]

# These paths now point to your 'data' folder in GitHub
node_configs = {
    1: 'data/Cleaned_Land_Data_1F.csv',
    2: 'data/Cleaned_Land_Data_Node2_Strict.csv',
    3: 'data/Cleaned_Land_Data_3F.csv',
    4: 'data/Cleaned_Land_Data_4.csv',
    5: 'data/XGBoost_Ready_Data.xlsx',
    7: 'data/Cleaned_Land_Data_7F.csv'
}

# --- 2. TRAINING LOGIC ---
@st.cache_resource
def train_hybrid_models():
    linear_models, xgb_models, std_devs, node_data_ranges = {}, {}, {}, {}
    
    for node_id, path in node_configs.items():
        if not os.path.exists(path):
            continue
        
        df = pd.read_excel(path) if path.endswith('.xlsx') else pd.read_csv(path)
        
        # Helper to find columns
        def find_c(keywords):
            for c in df.columns:
                if all(k.upper() in c.upper() for k in keywords): return c
            return None

        # Clean Year & Price
        yr_c = find_c(['YEAR'])
        if not yr_c: continue
        df['YEAR'] = pd.to_numeric(df[yr_c], errors='coerce')
        df = df[df['Unit price'] > 10].dropna(subset=['YEAR']).copy()

        # Simple Normalization for distances
        df['NH_KM'] = pd.to_numeric(df[find_c(['NH']) or yr_c], errors='coerce').fillna(0) / 1000
        df['AREA'] = pd.to_numeric(df[find_c(['AREA']) or find_c(['EXTENT'])], errors='coerce').fillna(0)
        df['LU_Ex_Pri'] = pd.to_numeric(df['LU_Ex_Pri'], errors='coerce').fillna(10).astype(int)

        # Hybrid Training
        X_time = df[['YEAR']]
        y_log = np.log1p(df['Unit price'])
        lin_reg = LinearRegression().fit(X_time, y_log)
        
        res = y_log - lin_reg.predict(X_time)
        X_feat = df[['YEAR', 'LU_Ex_Pri', 'NH_KM', 'AREA']].copy()
        X_feat['LU_Ex_Pri'] = pd.Categorical(X_feat['LU_Ex_Pri'], categories=ALL_LU_CODES)
        
        xgb_reg = xgb.XGBRegressor(n_estimators=100, enable_categorical=True)
        xgb_reg.fit(X_feat, res)
        
        linear_models[node_id] = lin_reg
        xgb_models[node_id] = xgb_reg
        std_devs[node_id] = np.std(res - xgb_reg.predict(X_feat))
        node_data_ranges[node_id] = {'yr_min': int(df['YEAR'].min()), 'yr_max': int(df['YEAR'].max())}
        
    return linear_models, xgb_models, std_devs, node_data_ranges

# Run Training
lin_m, xgb_m, std_s, ranges = train_hybrid_models()

# --- 3. UI ---
st.title("Vrinda's Land Value Prediction Engine")

if not xgb_m:
    st.error("No data found in the 'data' folder. Please check your file names.")
else:
    node = st.selectbox("Select Node", options=list(xgb_m.keys()))
    lu = st.selectbox("Land Use Type", options=list(lu_map.keys()), format_func=lambda x: lu_map[x])
    area = st.number_input("Area (sq.m)", value=1000)
    year = st.slider("Target Year", ranges[node]['yr_min'], ranges[node]['yr_max']+10, ranges[node]['yr_max'])

    if st.button("Calculate Value"):
        # Prediction Logic
        X_pred = pd.DataFrame({'YEAR': [year], 'LU_Ex_Pri': [lu], 'NH_KM': [0.5], 'AREA': [area]})
        X_pred['LU_Ex_Pri'] = pd.Categorical(X_pred['LU_Ex_Pri'], categories=ALL_LU_CODES)
        
        val_log = lin_m[node].predict(X_pred[['YEAR']])[0] + xgb_m[node].predict(X_pred)[0]
        unit_price = np.expm1(val_log)
        
        st.success(f"Estimated Unit Price: ₹{unit_price:,.2f} per sq.m")
        st.metric("Total Property Value", f"₹{unit_price * area:,.2f}")