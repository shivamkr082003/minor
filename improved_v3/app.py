"""Smart-RAG web app. From the improved_v3 folder: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Smart-RAG", page_icon=":material/manage_search:", layout="wide")
st.navigation([st.Page("views/ask.py", title="Ask a question", icon=":material/chat:", default=True), st.Page("views/dashboard.py", title="Results dashboard", icon=":material/monitoring:")]).run()
