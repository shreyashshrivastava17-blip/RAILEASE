import streamlit as st
import pandas as pd
import random
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="RailEase", page_icon="🚆", layout="wide")

st.title("🚆 RailEase")
st.subheader("AI-Based Railway Reservation & Train Delay Prediction System")
st.caption("Academic mini-project prototype | Demo only — not connected to IRCTC or Indian Railways.")

TRAINS = [
    {"number": "12002", "name": "Bhopal Shatabdi", "source": "Bhopal", "destination": "New Delhi", "fare": 900, "delay": 15},
    {"number": "12155", "name": "Bhopal Express", "source": "Bhopal", "destination": "Hazrat Nizamuddin", "fare": 650, "delay": 35},
    {"number": "12625", "name": "Kerala Express", "source": "Bhopal", "destination": "New Delhi", "fare": 720, "delay": 55},
    {"number": "11078", "name": "Jhelum Express", "source": "Bhopal", "destination": "Pune", "fare": 780, "delay": 75},
    {"number": "22192", "name": "Jabalpur Express", "source": "Bhopal", "destination": "Jabalpur", "fare": 400, "delay": 10},
]

@st.cache_resource
def train_model():
    data_path = Path(__file__).with_name("sample_training_data.csv")
    data = pd.read_csv(data_path)
    X = data[["distance_km", "weather_score", "traffic_score", "departure_hour"]]
    y = data["delay_class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy

model, accuracy = train_model()

tab1, tab2, tab3 = st.tabs(["🔎 Train Search", "🤖 Delay Prediction", "🎫 Demo Booking"])

with tab1:
    st.header("Search Trains")
    c1, c2 = st.columns(2)
    source = c1.selectbox("From", sorted(set(t["source"] for t in TRAINS)))
    destination = c2.selectbox("To", sorted(set(t["destination"] for t in TRAINS)))
    matches = [t for t in TRAINS if t["source"] == source and t["destination"] == destination]
    if st.button("Search Trains"):
        if matches:
            st.dataframe(pd.DataFrame(matches)[["number", "name", "source", "destination", "fare"]], use_container_width=True)
        else:
            st.info("No sample train found for this route. Try Bhopal → New Delhi.")

with tab2:
    st.header("AI-Based Train Delay Risk Prediction")
    st.write("Enter sample journey conditions to estimate a delay-risk category.")
    c1, c2 = st.columns(2)
    distance = c1.number_input("Distance (km)", min_value=50, max_value=3000, value=700, step=50)
    weather = c2.slider("Weather severity (0 = clear, 10 = severe)", 0, 10, 3)
    traffic = c1.slider("Route traffic level (0 = low, 10 = high)", 0, 10, 5)
    hour = c2.slider("Departure hour (0–23)", 0, 23, 9)
    if st.button("Predict Delay Risk"):
        prediction = model.predict(pd.DataFrame([{
            "distance_km": distance, "weather_score": weather,
            "traffic_score": traffic, "departure_hour": hour
        }]))[0]
        st.success(f"Predicted delay risk: **{str(prediction).title()}**")
        st.caption(f"Demo model test accuracy on synthetic sample data: {accuracy:.1%}. This is not real-world railway accuracy.")

with tab3:
    st.header("Demo Ticket Booking")
    st.warning("This is a simulated academic booking. No real ticket is issued and the PNR is not valid for travel.")
    train_names = [f'{t["number"]} - {t["name"]}' for t in TRAINS]
    selected_train = st.selectbox("Select train", train_names)
    passenger = st.text_input("Passenger name")
    travel_class = st.selectbox("Class", ["Sleeper", "AC 3 Tier", "AC 2 Tier"])
    multiplier = {"Sleeper": 1.0, "AC 3 Tier": 1.8, "AC 2 Tier": 2.5}[travel_class]
    selected = TRAINS[train_names.index(selected_train)]
    st.write(f"Estimated demo fare: **₹{int(selected['fare'] * multiplier)}**")
    if st.button("Book Demo Ticket"):
        if passenger.strip():
            pnr = str(random.randint(1000000000, 9999999999))
            st.success("Demo booking created successfully.")
            st.write(f"Passenger: {passenger}")
            st.write(f"Train: {selected_train}")
            st.write(f"Demo PNR: **{pnr}**")
        else:
            st.error("Please enter passenger name.")

st.divider()
st.caption("Developed as a student mini-project by Shreyash Shrivastava | CSE (AI/ML), Semester III")
