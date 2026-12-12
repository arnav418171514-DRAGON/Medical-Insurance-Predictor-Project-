import streamlit as st
import os
from dotenv import load_dotenv
import requests

load_dotenv()

API_URL = os.getenv("API_URL")
FX_API_URL = "https://api.frankfurter.dev/v2/rate/usd/inr"
st.set_page_config(
    page_title= "Medical Insurance Cost Prediction",
    page_icon= "😏",
    layout= "centered",
)

# Converts dollars live to rupees
@st.cache_data(ttl=3600)
def get_usd_to_inr_rate() -> tuple[float, str]:
    response = requests.get(FX_API_URL, timeout=10)
    response.raise_for_status()
    data = response.json()
    return float(data["rate"]), data["date"]


# Changes the decimal system to Indian System 
def format_inr(amount: float) -> str:
    rounded = round(amount, 2)
    if rounded == 0:
        rounded = 0.0  # avoids "-₹0.00"
    sign = "-" if rounded < 0 else ""
    whole, dec = f"{abs(rounded):.2f}".split(".")

    if len(whole) > 3:
        last_three = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        groups.reverse()
        whole = ",".join(groups) + "," + last_three

    return f"{sign}₹{whole}.{dec}"

st.title("Medical-Insurance-Cost-Prediction")

st.info("This application predicts medical insurance charges based on user input features. Please provide the necessary information below to get an estimate of your insurance costs.")

st.subheader("Please fill in the following details:")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    sex = st.selectbox("Sex", options=["male", "female"])
    bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=100.0, value=25.0)

with col2:
    children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
    smoker = st.selectbox("Smoker", options=["yes", "no"])
    region = st.selectbox("Region", options=["northeast", "northwest", "southeast", "southwest"])

if st.button("✨Predict"):
    if not API_URL:
       st.error("API_URL is not configured. Check your .env file.")
       st.stop()

    payload = {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=20)
        response.raise_for_status()
        prediction_usd = float(response.json()["predicted_charges"])# This the key that converts the JSON output to dict and selected only the value of that key in dictionary
    except requests.RequestException as e:
        st.error("Unable To Reach Prediction Service")
        st.caption(str(e))
        st.stop()

    try:
        usd_to_inr, rate_date = get_usd_to_inr_rate()
        prediction_inr = prediction_usd * usd_to_inr
        st.success(f"Estimated Insurance Charges: {format_inr(prediction_inr)}")
        st.caption(
            f"Converted from ${prediction_usd:,.2f} USD at 1 USD = ₹{usd_to_inr:.2f} "
            f"(reference rate date: {rate_date})."
        )
    except (requests.RequestException, KeyError, ValueError) as e:
        st.success(f"Estimated Insurance Charges: ${prediction_usd:,.2f}")
        st.warning(f"Currency conversion unavailable right now ({e}). Showing USD instead.")

    