import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LinearRegression
import os

import base64

def set_bg_code():
    with open("assets/background.jpg", "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    
    st.markdown(
        f"""
        <style>
        /* This sets the main background image */
        .stApp {{
            background-image: url("data:image/png;base64,{encoded_string.decode()}");
            background-attachment: fixed;
            background-size: cover;
        }}

        /* This adds a semi-transparent black box behind your main text */
        [data-testid="stMainBlockContainer"] {{
            background-color: rgba(0, 0, 0, 0.7); /* 0.7 is the darkness level */
            padding: 40px;
            border-radius: 15px;
            color: white;
        }}

        /* This ensures the sidebar also has a dark background */
        [data-testid="stSidebar"] {{
            background-color: rgba(0, 0, 0, 0.8);
        }}

        /* Make all text white so it pops against the black background */
        h1, h2, h3, p, span, label {{
            color: white !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Call the function
set_bg_code()
# --- PAGE SETUP ---
st.set_page_config(page_title="NH-544 Valuation Engine", layout="wide")

# --- 1. CONFIGURATION & MAPPINGS ---
lu_map = {10: 'Residential', 20: 'Commercial', 30: 'Industrial', 40: 'Institutional', 
          50: 'Open Space', 60: 'Agriculture', 70: 'Forest', 80: 'Transportation'}
ALL_LU_CODES = [10, 20, 30, 40, 50, 60, 70, 80]

node_configs = {
    1: 'data/Cleaned_Land_Data_1F.csv',
    2: 'data/Cleaned_Land_Data_Node2_Strict.csv',
    3: 'data/Cleaned_Land_Data_3F.csv',
    4: 'data/Cleaned_Land_Data_4.csv',
    5: 'data/XGBoost_Ready_Data.xlsx',
    7: 'data/Cleaned_Land_Data_7F.csv'
}

# Administrative Options
taluk_options = ["Anaimalai", "Annur", "Coimbatore North", "Kinathukkdavu", "Madukkarai", 
                 "Mettupalayam", "Perur", "Pollachi", "Sulur", "Valparai"]

village_options = ["Aathupollachi", "Ambarampalayam", "Anaimalai", "Angalakurichi", "Arthanaripalayam", 
                   "Jallipatty", "Kaliyapuram", "Kambalapatty", "Kariyamcheittipalayam", "Kottur", 
                   "Marchanaickenpalayam", "Naickenpalayam", "Nallur", "Odayakulam", "Pazhayur", 
                   "Periyapodu", "Pethanaickenur", "Pilisinampalayam", "S.Ponnapuram", "Samathur", 
                   "Singanallur", "Somanthurai", "Thalavaipalayam", "Thenkumarapalayam", "Thensittor", 
                   "Thondamuthur", "Thuraiyur", "Vakkampalayam", "Veeralpathy", "Vettaikaranputhur"]

# --- HELPER FUNCTIONS ---
def find_col(df, keywords):
    for col in df.columns:
        if all(word.upper() in col.upper() for word in keywords): return col
    return None

def normalize_to_km(series):
    val = pd.to_numeric(series, errors='coerce').fillna(0)
    return val.apply(lambda x: x if abs(x) < 10 else x / 1000)

# --- STEP 2: HYBRID MODEL TRAINING (CACHED) ---
@st.cache_resource
def train_hybrid_models():
    linear_models, xgb_models, std_devs, node_data_ranges = {}, {}, {}, {}
    
    for node_id, path in node_configs.items():
        if not os.path.exists(path): continue
        df_node = pd.read_excel(path) if path.endswith('.xlsx') else pd.read_csv(path)
        
        year_col = find_col(df_node, ['YEAR'])
        if not year_col: continue
            
        df_node['YEAR'] = pd.to_numeric(df_node[year_col], errors='coerce')
        df_node = df_node[df_node['Unit price'] > 10].dropna(subset=['YEAR']).copy()

        Q1, Q3 = df_node['Unit price'].quantile(0.25), df_node['Unit price'].quantile(0.75)
        IQR = Q3 - Q1
        df_node = df_node[(df_node['Unit price'] >= Q1 - 1.5 * IQR) & (df_node['Unit price'] <= Q3 + 1.5 * IQR)].copy()

        df_node['NH_KM'] = normalize_to_km(df_node[find_col(df_node, ['NH']) or find_col(df_node, ['DIST', '544'])])
        for s in ['HOSPITAL', 'SCHOOL', 'COLLEGE']:
            c = find_col(df_node, [s])
            if c: df_node[f'T_{s}'] = normalize_to_km(df_node[c])
        
        soc_cols = [c for c in df_node.columns if c.startswith('T_')]
        df_node['MIN_SOCIAL_DIST'] = df_node[soc_cols].min(axis=1).fillna(1.0)
        df_node['LU_Ex_Pri'] = pd.to_numeric(df_node['LU_Ex_Pri'], errors='coerce').fillna(10).astype(int)
        df_node['AREA'] = pd.to_numeric(df_node[find_col(df_node, ['AREA']) or find_col(df_node, ['EXTENT'])], errors='coerce').fillna(0)

        X_time = df_node[['YEAR']]
        y_log = np.log1p(df_node['Unit price'])
        lin_reg = LinearRegression().fit(X_time, y_log)
        
        residuals = y_log - lin_reg.predict(X_time)
        X_features = df_node[['YEAR', 'LUTI', 'LU_Ex_Pri', 'NH_KM', 'MIN_SOCIAL_DIST', 'AREA']].copy()
        X_features['LU_Ex_Pri'] = pd.Categorical(X_features['LU_Ex_Pri'], categories=ALL_LU_CODES)
        
        xgb_reg = xgb.XGBRegressor(n_estimators=1000, max_depth=4, enable_categorical=True, tree_method="hist", learning_rate=0.03)
        xgb_reg.fit(X_features, residuals)
        
        linear_models[node_id] = lin_reg
        xgb_models[node_id] = xgb_reg
        std_devs[node_id] = np.std(residuals - xgb_reg.predict(X_features))
        node_data_ranges[node_id] = {
            'nh_min': float(df_node['NH_KM'].min()), 'nh_max': float(df_node['NH_KM'].max()),
            'soc_min': float(df_node['MIN_SOCIAL_DIST'].min()), 'soc_max': float(df_node['MIN_SOCIAL_DIST'].max()),
            'area_min': float(df_node['AREA'].min()), 'area_max': float(df_node['AREA'].max()),
            'yr_min': int(df_node['YEAR'].min()), 'yr_max': int(df_node['YEAR'].max())
        }
    return linear_models, xgb_models, std_devs, node_data_ranges

lin_mods, xgb_mods, std_s, ranges = train_hybrid_models()

# --- STEP 3: DASHBOARD UI ---
st.title("NH-544 Land Valuation & Forecast Engine")

if not xgb_mods:
    st.error("No valid data found in the 'data' folder. Check filenames.")
else:
    # --- SIDEBAR INPUTS ---
    st.sidebar.header("Administrative Details")
    dist_sel = st.sidebar.selectbox("District:", options=["Coimbatore"])
    taluk_sel = st.sidebar.selectbox("Taluk:", options=taluk_options)
    village_sel = st.sidebar.selectbox("Village:", options=village_options)
    survey_no = st.sidebar.text_input("Survey No:", placeholder="e.g. 124/A")

    st.sidebar.divider()
    st.sidebar.header("Property Technical Details")
    node_id = st.sidebar.selectbox("Select Data Node:", options=list(xgb_mods.keys()))
    
    r = ranges[node_id]
    luti = st.sidebar.selectbox("LUTI Level:", options=[0, 1, 2], format_func=lambda x: ['Low', 'Med', 'High'][x])
    lu_code = st.sidebar.selectbox("Land Use Type:", options=list(lu_map.keys()), format_func=lambda x: lu_map[x])
    nh_dist = st.sidebar.slider("Distance to NH (KM):", r['nh_min'], r['nh_max'], r['nh_min'])
    soc_dist = st.sidebar.slider("Min Social Distance (KM):", r['soc_min'], r['soc_max'], r['soc_min'])
    area_m2 = st.sidebar.number_input("Area (Sq.m):", value=1000.0)
    year = st.sidebar.slider("Forecast Year:", r['yr_min'], r['yr_max'] + 20, r['yr_max'])

    # --- CALCULATION ---
    if st.sidebar.button("Calculate Valuation Report"):
        # Prepare input
        X_f = pd.DataFrame({
            'YEAR': [year], 'LUTI': [luti], 'LU_Ex_Pri': [lu_code], 
            'NH_KM': [nh_dist], 'MIN_SOCIAL_DIST': [soc_dist], 'AREA': [area_m2]
        })
        X_f['LU_Ex_Pri'] = pd.Categorical(X_f['LU_Ex_Pri'], categories=ALL_LU_CODES)

        # Hybrid Prediction
        lin_pred = lin_mods[node_id].predict(X_f[['YEAR']])
        res_pred = xgb_mods[node_id].predict(X_f)
        total_log_pred = lin_pred[0] + res_pred[0]
        
        # Values
        unit_price = np.expm1(total_log_pred)
        total_value = unit_price * area_m2
        area_cents = area_m2 / 40.4686
        
        # Confidence
        std_v = std_s[node_id]
        low_unit = np.expm1(total_log_pred - 1.28 * std_v)
        high_unit = np.expm1(total_log_pred + 1.28 * std_v)

        # --- DISPLAY REPORT ---
        st.header(f"Valuation Report: Survey {survey_no if survey_no else 'N/A'}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📍 Location Details")
            st.write(f"**District:** {dist_sel}")
            st.write(f"**Taluk:** {taluk_sel}")
            st.write(f"**Village:** {village_sel}")
            st.write(f"**Survey No:** {survey_no if survey_no else 'Not Provided'}")
            st.write(f"**Forecast Year:** {year}")
        
        with col2:
            st.subheader("📐 Property Summary")
            st.write(f"**Land Use:** {lu_map[lu_code]}")
            st.write(f"**Area:** {area_m2:,.2f} m²")
            st.write(f"**Area in Cents:** {area_cents:,.2f} Cents")
            st.write(f"**NH Proximity:** {nh_dist:.2f} KM")

        st.divider()
        
        # Final Estimates
        m1, m2 = st.columns(2)
        m1.metric("Estimated Unit Price", f"INR {unit_price:,.2f} / m²")
        m2.metric("Estimated Total Value", f"INR {total_value:,.2f}")

        st.subheader("Market Confidence Range (80%)")
        st.info(f"Market Range: **INR {low_unit * area_m2:,.2f}** to **INR {high_unit * area_m2:,.2f}**")