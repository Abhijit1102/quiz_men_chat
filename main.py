import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from mental_health_chatbot import mental_health_chatbot_app
from quiz_generator_app import quiz_generator_app  

page = st.sidebar.selectbox(
    "Select App",
    ["Mental Health Chatbot", "MCQ Quiz Generator"]
)

if page == "Mental Health Chatbot":
    mental_health_chatbot_app()
elif page == "MCQ Quiz Generator":
    quiz_generator_app()
