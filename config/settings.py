# Настройки приложения
import streamlit as st

def setup_page():
    """Настройка страницы Streamlit"""
    st.set_page_config(
        page_title="AutoEDA - Automated Exploratory Data Analysis",
        layout="wide",
        initial_sidebar_state="expanded"
    )