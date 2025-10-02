import streamlit as st
import json
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# JSON response schema
RESPONSE_JSON = [
    {"question": "Sample question?", "options": ["A","B","C","D"], "answer": "A"}
]

def safe_invoke(sequence, inputs, retries=2):
    for attempt in range(retries):
        try:
            return sequence.invoke(inputs)
        except Exception as e:
            if attempt < retries-1:
                continue
            else:
                st.error(f"Failed after {retries} retries: {e}")
                raise

def quiz_generator_app():
    st.set_page_config(page_title="MCQ Quiz Generator", layout="wide")
    st.title("📝 Document-based MCQ Quiz Generator")

    file_upload = st.file_uploader("Upload a text file", type=["txt"])
    subject = st.text_input("Subject")
    tone = st.selectbox("Tone", ["Formal", "Informal", "Friendly", "Humorous"])
    num_questions = st.number_input("Number of Questions", min_value=1, max_value=50, value=5)

    if "quiz" not in st.session_state: st.session_state.quiz = []
    if "answers" not in st.session_state: st.session_state.answers = {}
    if "submitted" not in st.session_state: st.session_state.submitted = False

    TEMPLATE = """
    Text:{text}
    You are an expert MCQ maker. Create {number} unique multiple choice questions for {subject} students in {tone} tone. 
    Return the response strictly as JSON, following this template exactly: {response_json}
    Do not include any explanation or extra text.
    """
    TEMPLATE2 = """
    You are an expert English writer. Evaluate the MCQ quiz for {subject} students.
    Update any question that does not match student abilities and adjust the tone.
    Return ONLY the updated quiz as valid JSON.
    Quiz:
    {quiz}
    """

    if st.button("Generate Quiz"):
        if not file_upload:
            st.warning("Upload a file first")
            return
        if not OPENAI_API_KEY:
            st.warning("Set OPENAI_API_KEY in .env")
            return

        # Save to temp file
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, mode="wb", suffix=".txt") as tmp:
            tmp.write(file_upload.getbuffer())
            tmp_path = tmp.name

        try:
            with open(tmp_path, "r", encoding="utf-8") as f:
                text_content = f.read()
        except UnicodeDecodeError:
            with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
                text_content = f.read()

        # Remove the temp file immediately after reading
        os.remove(tmp_path)

        with st.spinner("Generating quiz..."):
            llm = ChatOpenAI(api_key=OPENAI_API_KEY, model=OPENAI_MODEL, temperature=0.5)
            parser = JsonOutputParser()
            format_instructions = parser.get_format_instructions()

            generate_runnable = RunnableLambda(
                lambda inputs: llm.invoke(
                    TEMPLATE.format(
                        text=inputs["text"],
                        number=inputs["number"],
                        subject=inputs["subject"],
                        tone=inputs["tone"],
                        response_json=json.dumps(RESPONSE_JSON)
                    ) + f"\n\n{format_instructions}"
                )
            ) | parser

            review_runnable = RunnableLambda(
                lambda quiz: llm.invoke(
                    TEMPLATE2.format(
                        subject=subject,
                        quiz=json.dumps(quiz, indent=2)
                    ) + f"\n\n{format_instructions}"
                )
            ) | parser

            sequence = generate_runnable | review_runnable

            try:
                quiz = safe_invoke(sequence, {
                    "text": text_content,
                    "number": num_questions,
                    "subject": subject,
                    "tone": tone
                })
            except Exception:
                st.stop()

            st.session_state.quiz = quiz
            st.session_state.submitted = False
            st.session_state.answers = {}

    # Display quiz and handle answers
    if st.session_state.quiz:
        st.subheader("Take the Quiz")
        for idx, q in enumerate(st.session_state.quiz):
            if idx not in st.session_state.answers: st.session_state.answers[idx] = None
            options = q["options"]
            default_index = options.index(st.session_state.answers[idx]) if st.session_state.answers[idx] else 0
            st.session_state.answers[idx] = st.radio(q["question"], options, index=default_index, key=f"q{idx}")

        if st.button("Submit Answers"):
            st.session_state.submitted = True

    if st.session_state.submitted:
        st.subheader("Results")
        for idx, q in enumerate(st.session_state.quiz):
            user_ans = st.session_state.answers[idx]
            correct_ans = q["answer"]
            if user_ans == correct_ans:
                st.success(f"Q{idx+1}: {q['question']} ✅ Correct")
            else:
                st.error(f"Q{idx+1}: {q['question']} ❌ Wrong. Correct: {correct_ans}")
