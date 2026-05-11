import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import io
import base64
from datetime import datetime
import warnings

try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    PLOTLY_AVAILABLE = False

warnings.filterwarnings('ignore')

# ==========================================
# 1. Page Configuration & Dark Mode
# ==========================================
st.set_page_config(
    page_title="SmartRent - AI House Rent Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark/light mode and professional styling
st.markdown("""
<style>
    /* Main container padding */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Metric cards */
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .dark-mode .metric-card {
        background-color: #2d2d2d;
    }
</style>
""", unsafe_allow_html=True)

# Dark mode toggle using session state
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

def toggle_dark_mode():
    st.session_state.dark_mode = not st.session_state.dark_mode

st.sidebar.button("🌓 Toggle Dark Mode", on_click=toggle_dark_mode)

# ==========================================
# 2. Data Loading & Preprocessing with Outlier Removal
# ==========================================
@st.cache_data
def load_and_preprocess():
    data = pd.read_csv("Hyderabad_House_Data.csv")
    
    # Clean Washrooms - extract numeric values
    data["Washrooms"] = data["Washrooms"].astype(str).str.extract(r'(\d+)').astype(float)
    data["Washrooms"] = data["Washrooms"].fillna(data["Washrooms"].median())
    
    # Clean Tennants
    data["Tennants"] = data["Tennants"].fillna(data["Tennants"].mode()[0])
    
    # Extract numeric area
    data["Area"] = data["Area"].astype(str).str.extract(r'(\d+)').astype(float)
    data["Area"] = data["Area"].fillna(data["Area"].median())
    
    # Convert price
    data["Price"] = data["Price"].astype(str).str.replace(',', '', regex=False).astype(float)
    
    # Remove outliers using IQR (Price)
    Q1 = data["Price"].quantile(0.25)
    Q3 = data["Price"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    data_clean = data[(data["Price"] >= lower_bound) & (data["Price"] <= upper_bound)]
    
    st.sidebar.info(f"Removed {len(data)-len(data_clean)} outliers based on price IQR.")
    return data_clean

@st.cache_resource
def train_advanced_model(data):
    # Copy to avoid modifying cached data
    df = data.copy()
    
    # Encode categoricals
    le_bedrooms = LabelEncoder()
    le_furnishing = LabelEncoder()
    le_tennants = LabelEncoder()
    
    df["Bedrooms"] = le_bedrooms.fit_transform(df["Bedrooms"])
    df["Furnishing"] = le_furnishing.fit_transform(df["Furnishing"])
    df["Tennants"] = le_tennants.fit_transform(df["Tennants"])
    
    X = df[["Bedrooms", "Washrooms", "Furnishing", "Tennants", "Area"]]
    y = df["Price"]
    
    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Hyperparameter tuning with GridSearchCV
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    base_model = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    
    # Cross-validation score
    cv_scores = cross_val_score(best_model, X_scaled, y, cv=5, scoring='r2')
    
    # Evaluate
    y_pred = best_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    # MAPE
    denom = np.where(y_test == 0, np.finfo(float).eps, y_test)
    mape = np.mean(np.abs((y_test - y_pred) / denom)) * 100
    
    # Feature importance
    feature_importance = pd.Series(best_model.feature_importances_, index=X.columns)
    
    return (best_model, scaler, le_bedrooms, le_furnishing, le_tennants,
            X_test, y_test, r2, mae, rmse, mape, cv_scores, feature_importance)

# Load data
with st.spinner("Loading and cleaning data..."):
    data = load_and_preprocess()

with st.spinner("Training advanced ML model (may take a few seconds)..."):
    (model, scaler, le_bedrooms, le_furnishing, le_tennants,
     X_test, y_test, r2, mae, rmse, mape, cv_scores, feature_importance) = train_advanced_model(data)

# ==========================================
# 3. Sidebar User Input with Session State
# ==========================================
st.sidebar.header("🏡 Property Details")

if 'inputs' not in st.session_state:
    st.session_state.inputs = {
        'bedroom': le_bedrooms.classes_[0],
        'washrooms': 2,
        'furnishing': le_furnishing.classes_[0],
        'tennants': le_tennants.classes_[0],
        'area': 1500
    }

# Bedroom type
st.session_state.inputs['bedroom'] = st.sidebar.selectbox(
    "Bedroom Type", 
    le_bedrooms.classes_,
    index=list(le_bedrooms.classes_).index(st.session_state.inputs['bedroom']) if st.session_state.inputs['bedroom'] in le_bedrooms.classes_ else 0
)
bedroom_enc = le_bedrooms.transform([st.session_state.inputs['bedroom']])[0]

# Washrooms
st.session_state.inputs['washrooms'] = st.sidebar.number_input(
    "Number of Washrooms", min_value=0, max_value=10, 
    value=st.session_state.inputs['washrooms'], step=1
)

# Furnishing
st.session_state.inputs['furnishing'] = st.sidebar.selectbox(
    "Furnishing Status", 
    le_furnishing.classes_,
    index=list(le_furnishing.classes_).index(st.session_state.inputs['furnishing']) if st.session_state.inputs['furnishing'] in le_furnishing.classes_ else 0
)
furnishing_enc = le_furnishing.transform([st.session_state.inputs['furnishing']])[0]

# Tennants type
st.session_state.inputs['tennants'] = st.sidebar.selectbox(
    "Preferred Tenants", 
    le_tennants.classes_,
    index=list(le_tennants.classes_).index(st.session_state.inputs['tennants']) if st.session_state.inputs['tennants'] in le_tennants.classes_ else 0
)
tennants_enc = le_tennants.transform([st.session_state.inputs['tennants']])[0]

# Area
st.session_state.inputs['area'] = st.sidebar.number_input(
    "Area (sq. ft.)", min_value=100, max_value=10000, 
    value=st.session_state.inputs['area'], step=50
)

# Predict button
if st.sidebar.button("💰 Predict Rent", use_container_width=True):
    input_features = np.array([[bedroom_enc, st.session_state.inputs['washrooms'], 
                                furnishing_enc, tennants_enc, st.session_state.inputs['area']]])
    input_scaled = scaler.transform(input_features)
    prediction = model.predict(input_scaled)[0]
    
    st.session_state.prediction = prediction
    st.session_state.show_prediction = True
else:
    st.session_state.show_prediction = False

# Display prediction if available
if st.session_state.get('show_prediction', False):
    st.sidebar.success(f"### Estimated Rent: ₹ {st.session_state.prediction:,.2f} / month")
    
    # Feedback system
    st.sidebar.markdown("---")
    st.sidebar.subheader("📝 Was this prediction accurate?")
    col_fb1, col_fb2 = st.sidebar.columns(2)
    if col_fb1.button("👍 Yes"):
        feedback = {"timestamp": datetime.now().isoformat(), "prediction": st.session_state.prediction, "rating": 1}
        st.sidebar.success("Thank you for your feedback!")
    elif col_fb2.button("👎 No"):
        feedback = {"timestamp": datetime.now().isoformat(), "prediction": st.session_state.prediction, "rating": 0}
        st.sidebar.info("We'll use this to improve our model.")
    # In production, save feedback to a file/database
else:
    st.sidebar.info("Click the button above to get a prediction.")

# ==========================================
# 4. Main Area: Model Performance & Insights
# ==========================================
st.title("🏠 SmartRent - AI House Rent Predictor")
st.markdown("### Advanced predictions for Hyderabad rental market")

# Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("R² Score", f"{r2:.3f}", help="Higher is better (1 = perfect)")
col2.metric("MAE", f"₹ {mae:.0f}", help="Average prediction error")
col3.metric("RMSE", f"₹ {rmse:.0f}", help="Root mean squared error")
col4.metric("MAPE", f"{mape:.1f}%", help="Mean absolute percentage error")

# Cross-validation scores
st.subheader("📊 Model Stability")
cv_df = pd.DataFrame({"Fold": range(1,6), "R² Score": cv_scores})
if PLOTLY_AVAILABLE:
    fig_cv = px.bar(cv_df, x="Fold", y="R² Score", title="Cross-Validation R² Scores", 
                    color="R² Score", color_continuous_scale="Viridis")
    st.plotly_chart(fig_cv, use_container_width=True)
else:
    st.warning("Plotly is not installed. Showing cross-validation results in a table.")
    st.dataframe(cv_df)

# Feature Importance
st.subheader("📈 Feature Importance")
fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(x=feature_importance.values, y=feature_importance.index, palette="viridis", ax=ax)
ax.set_xlabel("Importance")
ax.set_title("Which features influence rent the most?")
st.pyplot(fig)

# Actual vs Predicted
st.subheader("📉 Actual vs Predicted Prices (Test Set)")
y_pred = model.predict(scaler.transform(X_test))
fig2, ax2 = plt.subplots(figsize=(8,6))
ax2.scatter(y_test, y_pred, alpha=0.5, edgecolors='k', linewidth=0.5)
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_xlabel("Actual Price (₹)")
ax2.set_ylabel("Predicted Price (₹)")
ax2.set_title("Prediction Accuracy – Closer to red line = better")
st.pyplot(fig2)

# Pricing trends by bedroom type
st.subheader("📈 Average Rent by Bedroom Type")
bedroom_price = data.groupby("Bedrooms")["Price"].mean().reset_index()
fig3 = px.bar(bedroom_price, x="Bedrooms", y="Price", title="Average Rent vs Bedroom Type",
              color="Price", color_continuous_scale="Reds")
st.plotly_chart(fig3, use_container_width=True)

# Price distribution
st.subheader("💰 Rent Distribution in Dataset")
fig4 = px.histogram(data, x="Price", nbins=50, title="Distribution of Monthly Rents",
                    color_discrete_sequence=["#2E86C1"])
fig4.update_layout(bargap=0.1)
st.plotly_chart(fig4, use_container_width=True)

# Optional: Show raw data sample
with st.expander("🔍 View Dataset Sample"):
    st.dataframe(data.head(20))

# ==========================================
# 5. Advanced Feature: PDF Report Generation
# ==========================================
def generate_pdf_report():
    """Generate a PDF report of the prediction (requires reportlab)."""
    # Implementation would use reportlab or fpdf
    # For brevity, we'll create a download button that saves a CSV/HTML
    if st.session_state.get('show_prediction', False):
        report_data = {
            "Property Details": {
                "Bedroom Type": st.session_state.inputs['bedroom'],
                "Washrooms": st.session_state.inputs['washrooms'],
                "Furnishing": st.session_state.inputs['furnishing'],
                "Preferred Tenants": st.session_state.inputs['tennants'],
                "Area (sq ft)": st.session_state.inputs['area']
            },
            "Predicted Rent": f"₹ {st.session_state.prediction:,.2f}",
            "Model Performance": {
                "R² Score": r2,
                "MAE": f"₹ {mae:.0f}",
                "RMSE": f"₹ {rmse:.0f}",
                "MAPE": f"{mape:.1f}%"
            },
            "Generated On": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        df_report = pd.DataFrame(report_data).T
        csv = df_report.to_csv().encode('utf-8')
        st.download_button("📥 Download Prediction Report (CSV)", data=csv, 
                           file_name="rent_prediction_report.csv", mime="text/csv")
    else:
        st.info("Generate a prediction first to download report.")

if st.button("📄 Generate Report"):
    generate_pdf_report()

# ==========================================
# 6. Footer
# ==========================================
st.markdown("---")
st.caption("🚀 Built with Random Forest + Hyperparameter Tuning | Data-driven rental predictions for Hyderabad | Real-world ready")

# Run: streamlit run app.py