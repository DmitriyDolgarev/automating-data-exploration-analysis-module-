"""Модуль для загрузки и обработки данных"""
import pandas as pd
import seaborn as sns
import streamlit as st

class DataLoader:
    """Класс для загрузки данных"""
    
    @staticmethod
    def load_demo_data(dataset_name):
        """Загрузка демо-данных"""
        try:
            if dataset_name == "Titanic":
                return sns.load_dataset('titanic')
            elif dataset_name == "Iris":
                return sns.load_dataset('iris')
            elif dataset_name == "Tips":
                return sns.load_dataset('tips')
            elif dataset_name == "Housing Prices":
                return pd.read_csv(
                    'https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv'
                )
        except Exception as e:
            st.error(f"Ошибка при загрузке демо-данных: {e}")
            return None
    
    @staticmethod
    def load_uploaded_file(uploaded_file):
        """Загрузка данных из файла"""
        try:
            if uploaded_file.name.endswith('.csv'):
                return pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                return pd.read_excel(uploaded_file)
            else:
                st.error("Неподдерживаемый формат файла")
                return None
        except Exception as e:
            st.error(f"Ошибка при чтении файла: {e}")
            return None