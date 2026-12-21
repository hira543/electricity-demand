import streamlit as st
from model import train, predict

st.title("Bangladesh Electricity Demand Forecast")
model, best, scores, df, target = st.cache_resource(train)()
st.line_chart(df.set_index("date")["y"])
st.dataframe(scores, hide_index=True)

date = st.date_input("Date", df["date"].iloc[-1])
time = st.time_input("Time", df["date"].iloc[-1].time())
l1 = st.number_input("Previous record", value=float(df["y"].iloc[-1]))
l7 = st.number_input("7 records ago", value=float(df["y"].iloc[-7]))
if st.button("Predict"):
    st.success(f"{target}: {predict(model, f'{date} {time}', l1, l7):,.2f}  ({best})")
