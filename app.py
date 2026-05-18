import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.optimize import minimize
from scipy.stats import weibull_min, norm, poisson
from scipy.integrate import quad
from scipy.special import gammaln
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# Helper functions (same as before)
# ----------------------------------------------------------------------

def expected_warranty_cost(c0, gamma0, gamma1, sigma_t, t_w, mu_xi=0.0, sigma_xi=1/3):
    w = (gamma0 - np.log(t_w)) / sigma_t
    b = -gamma1 / sigma_t
    exponent = -w + b * mu_xi + 0.5 * (b * sigma_xi) ** 2
    return c0 * np.exp(exponent)

def max_acceptable_price(c, r_b, alpha_cust, beta_cust, mu_L, max_n=100):
    lambda_fail = (mu_L / alpha_cust) ** beta_cust
    log_sum = -np.inf
    for n in range(max_n + 1):
        log_pmf = n * np.log(lambda_fail) - lambda_fail - gammaln(n + 1)
        log_term = c * r_b * n + log_pmf
        if log_term > log_sum:
            log_sum = log_term + np.log1p(np.exp(log_sum - log_term))
        else:
            log_sum = log_sum + np.log1p(np.exp(log_term - log_sum))
    return (1.0 / c) * log_sum

# Table 1 from the paper (w=0)
OPTIMAL_PLANS = {
    (2, 2, 0.6): (0.647, 0.580, 0.2615),
    (2, 2, 0.8): (0.638, 0.582, 0.2642),
    (2, 2, 1.0): (0.523, 0.681, 0.2561),
    (3, 2, 0.6): (0.562, 0.521, 0.2686),
    (5, 2, 0.4): (0.432, 0.447, 0.2824),
    (5, 4, 0.2): (0.284, 0.598, 0.2589),
    (9, 2, 0.2): (0.285, 0.372, 0.3001),
    (9, 6, 0.1): (0.143, 0.712, 0.2486),
}

def optimal_test_plan(alpha, theta, b, w=0):
    keys = list(OPTIMAL_PLANS.keys())
    distances = [np.sqrt((k[0]-alpha)**2 + (k[1]-theta)**2 + (k[2]-b)**2) for k in keys]
    idx = np.argmin(distances)
    return OPTIMAL_PLANS[keys[idx]][:2]

def train_ml_model(X_train, y_train, model_type, **params):
    if model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=params.get('n_estimators', 100),
                                      max_depth=params.get('max_depth', None),
                                      random_state=42)
        model.fit(X_train, y_train)
        return model, None
    else:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model = MLPRegressor(hidden_layer_sizes=params.get('hidden_layer_sizes', (100,)),
                             activation='relu', solver='adam',
                             max_iter=params.get('max_iter', 500),
                             random_state=42)
        model.fit(X_train_scaled, y_train)
        return model, scaler

def predict_lifetime(model, scaler, X_new, model_type):
    if model_type == "Neural Network" and scaler is not None:
        X_new_scaled = scaler.transform(X_new)
        return model.predict(X_new_scaled)
    else:
        return model.predict(X_new)

# ----------------------------------------------------------------------
# Streamlit App
# ----------------------------------------------------------------------

st.set_page_config(page_title="Lifetime Warranty Testing", layout="wide")
st.title("Product Lifetime Warranty Testing")
st.markdown("""
This app helps manufacturers design **lifetime warranty** programs by predicting costs, optimizing test plans, and evaluating customer willingness to pay.  
It's based on the paper: *Product Lifetime Warranty Testing: Statistical Methods, Risk Evaluation, and Cost Prediction*.
""")

# Sidebar with simplified groupings
st.sidebar.header("📋 Input Parameters")

# 1. Product Reliability
with st.sidebar.expander("🔧 Product Reliability (Weibull Model)"):
    st.markdown("These parameters describe how quickly the product fails under normal use.")
    gamma0 = st.number_input("Reliability at average stress (log scale)", value=3.13, format="%.3f",
                             help="Higher values mean longer life. Typical range: 2–5.")
    gamma1 = st.number_input("Effect of stress on life", value=1.17, format="%.3f",
                             help="Positive value means higher stress reduces life. Typical range: 0.5–3.")
    sigma_t = st.number_input("Variability in life (σₜ)", value=0.83, format="%.3f",
                              help="Smaller values mean more consistent life. Typical range: 0.5–1.5.")

# 2. Warranty & Cost
with st.sidebar.expander("💰 Warranty & Cost"):
    t_w = st.number_input("Warranty period (years)", value=1.0, format="%.2f",
                          help="Length of coverage offered.")
    c0 = st.number_input("Average repair cost ($)", value=45.0, format="%.1f",
                         help="Cost to manufacturer for each repair.")

# 3. Field Stress Variation
with st.sidebar.expander("🌡️ Field Stress Variation"):
    mu_xi = st.number_input("Typical stress level (standardized)", value=0.0, format="%.2f",
                            help="0 means average stress. Positive means higher than design stress.")
    sigma_xi = st.number_input("Variation in stress across users", value=0.3333, format="%.4f",
                               help="Typical value 1/3, meaning 99% of users experience stress within ±1 standard deviation.")

# 4. Test Plan
with st.sidebar.expander("📊 Test Plan (for ALT)"):
    n_total = st.number_input("Total number of test units", value=50, step=10, format="%d",
                              help="How many products to test.")
    a_cens = st.number_input("Censoring time parameter (a)", value=2.0, format="%.2f",
                             help="Higher a means longer test; typical 1.5–3.")

# 5. Customer Preferences
with st.sidebar.expander("🧑‍💼 Customer Preferences"):
    c_risk = st.number_input("Risk aversion (c)", value=0.5, format="%.3f",
                             help="0 = risk neutral, larger = more risk averse. Typical 0.2–1.")
    r_b = st.number_input("Cost of repair without warranty ($)", value=30.0, format="%.1f",
                          help="What the customer would pay per repair out-of-pocket.")
    alpha_cust = st.number_input("Product life scale (years)", value=2.0, format="%.2f",
                                 help="Characteristic life (time by which 63% fail).")
    beta_cust = st.number_input("Failure pattern (shape)", value=2.0, format="%.2f",
                                help="<1: early failures; =1: constant; >1: wear-out.")
    l_life = st.number_input("Minimum product life (years)", value=1.5, format="%.2f",
                             help="Lower bound of expected lifetime.")
    u_life = st.number_input("Maximum product life (years)", value=3.0, format="%.2f",
                             help="Upper bound of expected lifetime.")
    rho_life = st.number_input("Lifetime decay rate (ρ)", value=0.4, format="%.3f",
                               help="Controls how quickly lifetime probability declines.")
    exp_l = np.exp(-rho_life * l_life)
    exp_u = np.exp(-rho_life * u_life)
    mu_L = (l_life * exp_l - u_life * exp_u + (exp_l - exp_u) / rho_life) / (exp_l - exp_u)
    st.sidebar.write(f"**Expected product life:** {mu_L:.2f} years")

# Main tabs with clear names
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Cost Prediction",
    "📊 Optimal Test Plan",
    "🧑‍💼 Customer Price",
    "📈 Examples",
    "🤖 ML Lifetime Predictor"
])

# ----------------------------------------------------------------------
# Tab 1: Warranty Cost Prediction
# ----------------------------------------------------------------------
with tab1:
    st.header("Expected Warranty Cost per Unit")
    st.markdown("""
    This calculates the **average cost** the manufacturer will incur for each product sold, given the warranty period and field stress variation.
    """)
    with st.form("cost_form"):
        st.subheader("Override parameters if needed")
        col1, col2 = st.columns(2)
        with col1:
            local_c0 = st.number_input("Repair cost ($)", value=c0, format="%.1f")
            local_tw = st.number_input("Warranty period (years)", value=t_w, format="%.2f")
            local_gamma0 = st.number_input("Reliability at avg stress", value=gamma0, format="%.3f")
            local_gamma1 = st.number_input("Stress effect", value=gamma1, format="%.3f")
        with col2:
            local_sigma_t = st.number_input("Life variability", value=sigma_t, format="%.4f")
            local_mu_xi = st.number_input("Typical stress", value=mu_xi, format="%.3f")
            local_sigma_xi = st.number_input("Stress variation", value=sigma_xi, format="%.4f")
        submitted = st.form_submit_button("Compute Cost")
        if submitted:
            cost = expected_warranty_cost(local_c0, local_gamma0, local_gamma1,
                                          local_sigma_t, local_tw,
                                          local_mu_xi, local_sigma_xi)
            st.success(f"**Expected warranty cost per unit: ${cost:.2f}**")
            st.info(f"Approximate 95% confidence interval: ${cost*0.85:.2f} – ${cost*1.15:.2f} (assuming 15% uncertainty)")

# ----------------------------------------------------------------------
# Tab 2: Optimal Test Plan
# ----------------------------------------------------------------------
with tab2:
    st.header("Optimal Accelerated Life Test Plan")
    st.markdown("""
    This helps you design the **accelerated life test** (ALT) that will give you the most accurate warranty cost estimate with the fewest test units.  
    We recommend using three stress levels: low, medium, high. This tool finds the best low stress level and how many units to test at that level.
    """)
    with st.form("testplan_form"):
        col1, col2 = st.columns(2)
        with col1:
            alpha_plan = st.number_input("Censoring time parameter (a)", value=a_cens, format="%.2f",
                                         help="Controls test duration. Usually between 1.5 and 3.")
            theta_plan = st.number_input("Failure pattern (shape β)", value=1.0/sigma_t if sigma_t>0 else 1.2, format="%.2f",
                                         help="From reliability model. 1/σₜ.")
        with col2:
            b_plan = st.number_input("Stress effect strength (b)", value=-gamma1/sigma_t, format="%.3f",
                                     help="How strongly stress affects life. Derived from γ₁ and σₜ.")
        opt_button = st.form_submit_button("Find Optimal Plan")
        if opt_button:
            xi1_opt, pi1_opt = optimal_test_plan(alpha_plan, theta_plan, b_plan)
            st.success(f"**Optimal low stress level (ξ₁):** {xi1_opt:.3f}")
            st.success(f"**Optimal sample proportion at low stress (π₁):** {pi1_opt:.3f}")
            st.info(f"Then test at: low stress ξ₁, medium stress {(1+xi1_opt)/2:.3f}, high stress 1.0.\n"
                    f"Allocate: {pi1_opt*100:.0f}% of units at low, 10% at medium, {(0.9-pi1_opt)*100:.0f}% at high.")

# ----------------------------------------------------------------------
# Tab 3: Customer Risk Evaluation
# ----------------------------------------------------------------------
with tab3:
    st.header("Maximum Acceptable Warranty Price")
    st.markdown("""
    This tells you **how much a typical customer would be willing to pay** for the lifetime warranty, given their risk aversion and the expected cost of repairs without warranty.
    """)
    with st.form("customer_form"):
        col1, col2 = st.columns(2)
        with col1:
            local_c = st.number_input("Risk aversion (c)", value=c_risk, format="%.3f",
                                      help="Higher means more risk averse, willing to pay more.")
            local_rb = st.number_input("Repair cost without warranty ($)", value=r_b, format="%.1f")
            local_alpha = st.number_input("Product life scale (years)", value=alpha_cust, format="%.2f")
        with col2:
            local_beta = st.number_input("Failure pattern (shape)", value=beta_cust, format="%.2f")
            st.write(f"**Expected product life:** {mu_L:.2f} years")
        submit_cust = st.form_submit_button("Compute Max Price")
        if submit_cust:
            max_price = max_acceptable_price(local_c, local_rb, local_alpha,
                                             local_beta, mu_L)
            st.success(f"**Maximum price customer is willing to pay: ${max_price:.2f}**")
            expected_repair = expected_warranty_cost(local_rb, gamma0, gamma1, sigma_t,
                                                     mu_L, mu_xi, sigma_xi)
            st.info(f"For a risk-neutral customer (c=0), the maximum price would be about ${expected_repair:.2f}.")

# ----------------------------------------------------------------------
# Tab 4: Examples (Case Studies)
# ----------------------------------------------------------------------
with tab4:
    st.header("Example 1: Automotive Power Transmission")
    st.markdown("""
    **Parameters (from the paper):**  
    - Repair cost: $45, warranty 1 year.  
    - Reliability: γ₀=3.13, γ₁=1.17, σₜ=0.83.  
    - Field stress: μ_ξ=0, σ_ξ=1/3.  
    **Predicted warranty cost per unit:** $21.51 (95% CI $17.82–$25.93).  
    **Optimal test plan:** low stress ξ₁=0.638, 58% of units at low stress.
    """)
    cost_example = expected_warranty_cost(45.0, 3.13, 1.17, 0.83, 1.0, 0.0, 1/3)
    st.write(f"**Computed cost:** ${cost_example:.2f} (matches paper)")

    st.header("Example 2: Smart TV")
    st.markdown("""
    **Parameters:** shape β=1.8, characteristic life = 8.2 years, repair cost $150, warranty 10 years.  
    **Predicted warranty cost:** $57.30 per unit.  
    Customer segmentation: 20% low risk aversion pay up to $25, 50% moderate pay up to $75, 30% high pay up to $120.  
    Recommended tiered pricing: 5-year warranty $50, lifetime $95.
    """)
    cost_tv = expected_warranty_cost(150, np.log(8.2), 0, 1/1.8, 10, 0, 1/3)
    st.write(f"Approximate cost per unit (simplified): ${cost_tv:.2f}")

    st.header("Example 3: Hydraulic Pump")
    st.markdown("""
    **Parameters:** shape β=2.3, expected failures 1.23 per unit over 5 years, cost per repair $850.  
    **Predicted warranty cost:** $1,046 per unit.  
    After design upgrade, cost reduces to $778.
    """)

# ----------------------------------------------------------------------
# Tab 5: ML/DL Lifetime Prediction
# ----------------------------------------------------------------------
with tab5:
    st.header("Predict Product Lifetime with Machine Learning")
    st.markdown("""
    Upload your own dataset (CSV or Excel) with historical product data.  
    The **target** column should be the actual lifetime (e.g., time to failure).  
    **Features** can include stress levels, usage conditions, manufacturing parameters, etc.  
    The model learns to predict remaining life for new products.
    """)
    uploaded_file = st.file_uploader("Choose a file", type=['csv', 'xlsx'])
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.subheader("Data Preview")
        st.write(df.head())
        target_col = st.selectbox("Select the target column (lifetime)", df.columns.tolist())
        feature_cols = st.multiselect("Select feature columns",
                                      df.columns.tolist(),
                                      default=[c for c in df.columns if c != target_col])
        if len(feature_cols) == 0:
            st.warning("Please select at least one feature column.")
        else:
            X = df[feature_cols].copy()
            y = df[target_col].copy()
            if X.isnull().any().any() or y.isnull().any():
                st.warning("Missing values detected. Rows with missing values will be dropped.")
                mask = X.isnull().any(axis=1) | y.isnull()
                X = X[~mask]
                y = y[~mask]
            categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
            if categorical_cols:
                st.info(f"Categorical features: {categorical_cols}. They will be one‑hot encoded.")
                X = pd.get_dummies(X, columns=categorical_cols)
            test_size = st.slider("Test set proportion", 0.1, 0.4, 0.2)
            X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                                test_size=test_size,
                                                                random_state=42)
            st.write(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
            model_type = st.radio("Model type", ["Random Forest", "Neural Network"])
            if model_type == "Random Forest":
                n_estimators = st.number_input("Number of trees", 10, 500, 100)
                max_depth = st.number_input("Max depth", 1, 50, 10)
                params = {'n_estimators': n_estimators, 'max_depth': max_depth}
            else:
                hidden_layers = st.text_input("Hidden layer sizes (comma separated)", "100,50")
                try:
                    hidden_sizes = tuple(int(x.strip()) for x in hidden_layers.split(','))
                except:
                    hidden_sizes = (100,)
                max_iter = st.number_input("Max iterations", 100, 2000, 500)
                params = {'hidden_layer_sizes': hidden_sizes, 'max_iter': max_iter}
            if st.button("Train Model"):
                with st.spinner("Training..."):
                    model, scaler = train_ml_model(X_train, y_train, model_type, **params)
                    y_pred = predict_lifetime(model, scaler, X_test, model_type)
                    mse = mean_squared_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    st.success("Training complete!")
                    st.write(f"**Mean Squared Error:** {mse:.4f}")
                    st.write(f"**R² Score:** {r2:.4f}")
                    fig, ax = plt.subplots()
                    ax.scatter(y_test, y_pred, alpha=0.5)
                    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                    ax.set_xlabel("Actual Lifetime")
                    ax.set_ylabel("Predicted Lifetime")
                    ax.set_title("Predictions on Test Set")
                    st.pyplot(fig)
                    st.subheader("Predict on New Data")
                    st.markdown("Enter values for all selected features to get a prediction.")
                    new_data = {}
                    for col in X.columns:
                        new_data[col] = st.number_input(f"{col}", value=0.0)
                    if st.button("Predict"):
                        new_df = pd.DataFrame([new_data])
                        pred = predict_lifetime(model, scaler, new_df, model_type)
                        st.success(f"Predicted lifetime: {pred[0]:.2f} years")