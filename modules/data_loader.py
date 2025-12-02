"""Модуль для загрузки и обработки данных"""
import pandas as pd
import seaborn as sns
import streamlit as st
import chardet
import numpy as np

class DataLoader:
    """Класс для загрузки данных с улучшенным функционалом"""
    
    @staticmethod
    def load_demo_data(dataset_name):
        """Загрузка демо-данных"""
        try:
            if dataset_name == "Titanic":
                df = sns.load_dataset('titanic')
                # Добавим пропуски для демонстрации
                df.loc[df.sample(frac=0.1).index, 'age'] = np.nan
                return df
            elif dataset_name == "Iris":
                return sns.load_dataset('iris')
            elif dataset_name == "Tips":
                return sns.load_dataset('tips')
            elif dataset_name == "Housing Prices":
                df = pd.read_csv(
                    'https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv'
                )
                # Добавим пропуски для демонстрации
                df.loc[df.sample(frac=0.1).index, 'total_bedrooms'] = np.nan
                return df
        except Exception as e:
            st.error(f"Ошибка при загрузке демо-данных: {e}")
            return None
    
    @staticmethod
    def load_uploaded_file(uploaded_file):
        """Загрузка данных из файла с автоматическим определением параметров"""
        try:
            if uploaded_file.name.endswith('.csv'):
                # Определяем кодировку
                raw_data = uploaded_file.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding']
                uploaded_file.seek(0)
                
                # Пробуем разные разделители
                separators = [',', ';', '\t', '|']
                df = None
                
                for sep in separators:
                    try:
                        uploaded_file.seek(0)
                        df = pd.read_csv(uploaded_file, sep=sep, encoding=encoding, 
                                        na_values=['?', 'NA', 'N/A', 'null', 'NULL', ''])
                        if df.shape[1] > 1:  # Если нашли больше одного столбца
                            st.info(f"Определен разделитель: '{sep}' | Кодировка: {encoding}")
                            break
                    except:
                        continue
                
                if df is None or df.shape[1] <= 1:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=encoding, 
                                   na_values=['?', 'NA', 'N/A', 'null', 'NULL', ''])
                
                return df
                
            elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                return pd.read_excel(uploaded_file, na_values=['?', 'NA', 'N/A', 'null', 'NULL', ''])
            else:
                st.error("Неподдерживаемый формат файла")
                return None
                
        except Exception as e:
            st.error(f"Ошибка при чтении файла: {e}")
            return None