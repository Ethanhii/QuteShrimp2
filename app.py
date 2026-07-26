import streamlit as st

from copilot import generate_copilot_advice


st.set_page_config(
    page_title="Shrimp Pond AI Copilot",
    page_icon="🦐",
)

st.title("🦐 Shrimp Pond AI Copilot")

# Temporary sample prediction
result = {
    "pond_id": "POND_001",
    "risk_level": "High",
    "risk_score": 0.78,
    "top_driver": "heavy rainfall",
    "temperature": 30.4,
    "rainfall": 26.0,
    "humidity": 88.0,
}


st.subheader("Current risk")

column1, column2, column3 = st.columns(3)

column1.metric("Pond", result["pond_id"])
column2.metric("Risk level", result["risk_level"])
column3.metric("Risk score", f'{result["risk_score"]:.0%}')


st.write(f'**Main risk factor:** {result["top_driver"]}')
st.write(f'**Temperature:** {result["temperature"]} °C')
st.write(f'**Rainfall:** {result["rainfall"]} mm')
st.write(f'**Humidity:** {result["humidity"]}%')

if st.button("Explain Risk"):
    with st.spinner("Preparing the explanation..."):
        advice = generate_copilot_advice(result)

    st.subheader("Copilot explanation")
    st.markdown(advice)


    