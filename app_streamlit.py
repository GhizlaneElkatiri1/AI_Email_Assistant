import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# Page config
st.set_page_config(page_title="Email Campaign Click Rate Predictor", page_icon="📧", layout="centered")
st.title("📧 Email Campaign Click Rate Predictor")

# --- Load trained model ---
model = joblib.load("ctr_model.pkl")

# --- Inputs ---
subject_length = st.number_input("✉️ Subject Length", min_value=1.0, value=45.0)
num_link = st.number_input("🔗 Number of Links", min_value=0.0, value=2.0)
hour_sent = st.slider("🕒 Hour Sent (0-23)", min_value=0, max_value=23, value=10)

day_of_week_map = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}
day_of_week_label = st.selectbox("📅 Day of Week", list(day_of_week_map.keys()), index=1)
day_of_week = day_of_week_map[day_of_week_label]

is_weekend_label = st.radio("🌴 Is Weekend?", ["No", "Yes"])
is_weekend = 1 if is_weekend_label == "Yes" else 0
content_length = st.number_input("📝 Content Length", min_value=1.0, value=120.0)
spam_score = st.slider("🚫 Spam Score (0.0 - 1.0)", min_value=0.0, max_value=1.0, value=0.15, step=0.01)
another_feature = st.number_input("⚙️ Another Feature", value=0.50)

# --- Prediction ---
if st.button("🚀 Predict"):
    new_email = pd.DataFrame([{
        "SubjectLength": subject_length,
        "NumLinks": num_link,
        "Hour": hour_sent,
        "DayOfWeek": day_of_week,
        "IsWeekend": is_weekend,
        "ContentLength": content_length,
        "SpamScore": spam_score, 
        "AnotherFeature": another_feature
    }])

    predicted = float(model.predict(new_email)[0])

    # Show result
    st.success(f"✅ Predicted Click Rate: {predicted:.4f}")

    # Progress bar
    st.progress(min(max(predicted, 0.0), 1.0))

    # Gauge chart
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted * 100,
        title={'text': "Click Rate (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "green"},
            'steps': [
                {'range': [0, 20], 'color': "red"},
                {'range': [20, 50], 'color': "yellow"},
                {'range': [50, 100], 'color': "lightgreen"}
            ],
        }
    ))
    st.plotly_chart(fig)

    # Contextual message
    if predicted < 0.2:
        st.warning("📉 This campaign has a **low chance** of clicks.")
    elif predicted < 0.5:
        st.info("📊 This campaign has a **medium chance** of clicks.")
    else:
        st.success("🚀 This campaign has a **high chance** of clicks!")
