import streamlit as st
from typing import List, Dict
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found in .env!")
    st.stop()

# -----------------------------
# Mental Health Rubric Model
# -----------------------------
class MentalHealthRubric(BaseModel):
    scores: Dict[str, int] = Field(..., description="Score per mental health category")
    explanations: Dict[str, str] = Field(..., description="Explanations for each score")
    average_score: float = Field(..., ge=0, le=10)
    summary: str = Field(..., description="Overall summary of mental health")

# -----------------------------
# Rubric Scorer
# -----------------------------
class MentalHealthRubricScorer:
    def __init__(self, api_key: str = OPENAI_API_KEY, model_name: str = "gpt-3.5-turbo", temperature: float = 0.5):
        self.model = ChatOpenAI(api_key=api_key, model_name=model_name, temperature=temperature)
        self.parser = JsonOutputParser(pydantic_object=MentalHealthRubric)

        self.prompt_template = PromptTemplate(
            template=(
                "Analyze the following mental health conversation between a doctor and patient:\n\n"
                "{chat_history}\n\n"
                "Based on the conversation, rate the patient's mental health using the following rubric:\n"
                "1. Mood Stability (0–10)\n"
                "2. Cognitive Clarity (0–10)\n"
                "3. Stress & Anxiety Levels (0–10)\n"
                "4. Social Engagement (0–10)\n"
                "5. Self-Esteem & Motivation (0–10)\n\n"
                "Provide:\n"
                "- A score (0–10) for each of the five categories\n"
                "- A short explanation for each score\n"
                "- The overall average score\n"
                "- A final summary of the patient's mental state\n\n"
                "Format your answer as JSON following this structure:\n"
                "{format_instructions}"
            ),
            input_variables=["chat_history"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )

        self.chain = self.prompt_template | self.model | self.parser

    def format_chat_history(self, conversation: List[Dict[str, str]]) -> str:
        return "\n".join(f"{msg['role'].title()}: {msg['content']}" for msg in conversation)

    def score_conversation(self, conversation: List[Dict[str, str]]) -> dict:
        chat_str = self.format_chat_history(conversation)
        return self.chain.invoke({'chat_history': chat_str})

# -----------------------------
# QA-style ChatBot
# -----------------------------
class QAChatBot:
    def __init__(self):
        self.model = ChatOpenAI(api_key=OPENAI_API_KEY, model_name="gpt-3.5-turbo", temperature=0.5)
        self.chat_history: List = []

    def ask(self, question: str, context: str = "") -> str:
        system_msg = SystemMessage(
            content=(
                f"You are a mental health screening doctor. "
                f"Based on the provided patient information: '{context}', "
                "engage in a conversation to assess the patient's mental health. "
                "Generate queries tailored to the patient's age and context."
            )
        )

        if not any(isinstance(msg, SystemMessage) for msg in self.chat_history):
            self.chat_history.append(system_msg)

        self.chat_history.append(HumanMessage(content=question))
        response = self.model.invoke(self.chat_history)
        self.chat_history.append(AIMessage(content=response.content))
        return response.content

# -----------------------------
# Streamlit App
# -----------------------------
def mental_health_chatbot_app():
    st.set_page_config(page_title="Mental Health Chatbot", page_icon="🧠", layout="centered")
    st.title("🧠 AI Mental Health Assessment Chatbot")

    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation: List[Dict[str, str]] = []
    if "bot" not in st.session_state:
        st.session_state.bot = QAChatBot()
    if "score_result" not in st.session_state:
        st.session_state.score_result = None

    # -----------------------------
    # Disable input and auto-generate report if conversation reaches 10
    # -----------------------------
    input_disabled = len(st.session_state.conversation) >= 10
    if input_disabled and st.session_state.score_result is None:
        scorer = MentalHealthRubricScorer()
        try:
            st.session_state.score_result = scorer.score_conversation(st.session_state.conversation)
            st.info("✅ Conversation limit reached. Mental health report generated.")
        except Exception as e:
            st.error(f"Error scoring conversation: {e}")

    # -----------------------------
    # Chat input form
    # -----------------------------
    with st.form(key="chat_form", clear_on_submit=True):
        user_msg = st.text_input("Your message:", "", disabled=input_disabled)
        submit = st.form_submit_button("Send", disabled=input_disabled)
        if submit and user_msg.strip() != "":
            st.session_state.conversation.append({"role": "user", "content": user_msg})
            ai_reply = st.session_state.bot.ask(user_msg)
            st.session_state.conversation.append({"role": "bot", "content": ai_reply})

    # -----------------------------
    # Display only the last message
    # -----------------------------
    if st.session_state.conversation:
        msg = st.session_state.conversation[-1]
        cls = "user-msg" if msg["role"] == "user" else "ai-msg"
        st.markdown(f"<div class='{cls}'><b>{msg['role'].title()}:</b> {msg['content']}</div>", unsafe_allow_html=True)

    # -----------------------------
    # Display Score Card
    # -----------------------------
    if st.session_state.score_result:
        result = st.session_state.score_result
        st.markdown("---")
        st.markdown(
            f"""
            <div style="max-width:800px; margin:auto; padding:20px; background-color:#ffffff; border-radius:16px; box-shadow:0 4px 12px rgba(0,0,0,0.1);">
                <h1 style="text-align:center; font-size:32px; font-weight:bold; margin-bottom:20px;">🧠 Mental Health Assessment Result</h1>
            """,
            unsafe_allow_html=True,
        )

        # Scores + explanations
        for category, score in result["scores"].items():
            explanation = result["explanations"].get(category, "")
            st.markdown(
                f"""
                <div style="background-color:#f3f3f3; padding:12px; border-radius:12px; border:1px solid #ddd; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:600; font-size:18px;">{category}</span>
                        <span style="color:#1E90FF; font-weight:700;">{score} / 10</span>
                    </div>
                    <div style="background-color:#e6f0ff; padding:10px; border-radius:8px; border:1px solid #b3d1ff;">
                        <p style="font-weight:600; color:#004080; margin:0 0 4px 0;">{category} Explanation</p>
                        <p style="margin:0;">{explanation}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Average Score
        st.markdown(
            f"""
            <div style="margin-top:20px;">
                <h2 style="font-size:24px; font-weight:600; margin-bottom:6px; color:#333333;">Average Score</h2>
                <p style="color:#28a745; font-size:20px; font-weight:bold;">{result['average_score']:.2f} / 10</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Summary
        st.markdown(
            f"""
            <div style="margin-top:20px;">
                <h2 style="font-size:24px; font-weight:600; margin-bottom:6px; color:#333333;">Final Summary</h2>
                <p style="background-color:#fff3cd; padding:12px; border-radius:10px; border:1px solid #ffeeba; color:#856404;">{result['summary']}</p>
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------
    # Chat CSS
    # -----------------------------
    st.markdown("""
    <style>
    .user-msg {background-color:#4caf50;color:white;padding:12px;border-radius:12px;margin:5px 0;max-width:80%;}
    .ai-msg {background-color:#673ab7;color:white;padding:12px;border-radius:12px;margin:5px 0;max-width:80%;}
    </style>
    """, unsafe_allow_html=True)

# -----------------------------
# Run the app
# # -----------------------------
# if __name__ == "__main__":
#     mental_health_chatbot_app()
