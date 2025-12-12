
import streamlit as st
import requests
import pandas as pd
import altair as alt

API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Action Recognition Demo", layout="wide")

st.title("Action Recognition & Prediction System")
st.markdown("Upload a video clip to classify the current action and predict the next one.")

uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Display video
    st.video(uploaded_file)
    
    if st.button("Analyze Video"):
        with st.spinner("Processing..."):
            try:
                files = {"file": uploaded_file.getvalue()}
                response = requests.post(API_URL, files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Current Action Probabilities")
                        curr_df = pd.DataFrame(data["current_action"])
                        chart_curr = alt.Chart(curr_df).mark_bar().encode(
                            x='score:Q',
                            y=alt.Y('class:O', sort='-x')
                        )
                        st.altair_chart(chart_curr, use_container_width=True)
                        
                    with col2:
                        st.subheader("Next Action Prediction")
                        next_df = pd.DataFrame(data["next_action"])
                        chart_next = alt.Chart(next_df).mark_bar(color='orange').encode(
                            x='score:Q',
                            y=alt.Y('class:O', sort='-x')
                        )
                        st.altair_chart(chart_next, use_container_width=True)
                        
                else:
                    st.error(f"Error: {response.text}")
                    
            except Exception as e:
                st.error(f"Connection Error: {e}")
                st.info("Ensure the backend API is running: `uvicorn action_system.api.infer_server:app --reload`")

st.sidebar.markdown("### System Info")
st.sidebar.info("Model: R3D_18 + LSTM")
st.sidebar.info("Classes: 101 (UCF101 dummy)")
