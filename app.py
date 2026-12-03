import streamlit as st
import pandas as pd
import joblib

# Load trained model bundle
bundle = joblib.load('churn_model.pkl')
model = bundle['model']
scaler = bundle['scaler']
features = bundle['features']

st.set_page_config(page_title='E-Retail Churn Predictor', layout='centered')
st.title('E-Retail Customer Churn Predictor')
st.write('Predict customer churn risk using the trained Decision Tree model (Group 7 - IS388).')

# User input fields matching training feature order
col1, col2 = st.columns(2)
with col1:
    age = st.number_input('Age', min_value=18, max_value=100, value=35)
    recency = st.number_input('Days Since Last Purchase (Recency_Days)', min_value=0, max_value=400, value=30)
    prev_purchases = st.number_input('Previous Purchases Count', min_value=1, max_value=100, value=10)

with col2:
    total_spent = st.number_input('Total Spent (USD)', min_value=0.0, max_value=10000.0, value=500.0)
    avg_rating = st.slider('Average Review Rating', min_value=1.0, max_value=5.0, value=3.8, step=0.1)
    promo_ratio = st.slider('Promo Code Usage Ratio', min_value=0.0, max_value=1.0, value=0.1, step=0.05)

if st.button('Predict Churn Risk'):
    input_df = pd.DataFrame(
        [[age, recency, prev_purchases, total_spent, avg_rating, promo_ratio]],
        columns=features
    )
    input_scaled = scaler.transform(input_df)

    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader('Prediction Result')
    if pred == 1:
        st.error(f'HIGH CHURN RISK (Churn Probability: {prob:.1%})')
        st.write('Recommended Action: Trigger immediate win-back / retention offer.')
    else:
        st.success(f'ACTIVE / RETAINED (Churn Probability: {prob:.1%})')
        st.write('Recommended Action: Maintain standard engagement / loyalty perks.')
