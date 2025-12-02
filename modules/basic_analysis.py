"""Модуль базового анализа данных"""
import pandas as pd
import numpy as np
import streamlit as st

class BasicAnalysis:
    def __init__(self, df):
        self.df = df
    
    def display_basic_info(self):
        """Отображение базовой информации о данных"""
        st.subheader("Первые 5 строк датасета")
        st.dataframe(self.df.head(), width='stretch')

        st.subheader("Последние 5 строк датасета")
        st.dataframe(self.df.tail(), width='stretch')

        st.subheader("Базовая информация о данных")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Количество строк", self.df.shape[0])
        with col2:
            st.metric("Количество столбцов", self.df.shape[1])
        with col3:
            st.metric("Пропущенные значения", self.df.isnull().sum().sum())
        with col4:
            st.metric("Дубликаты", self.df.duplicated().sum())

        # Информация о типах данных - ИСПРАВЛЕННАЯ ВЕРСИЯ
        st.write("**Типы данных:**")
        
        # Способ 1: Самый простой и надежный
        dtype_summary = {}
        for dtype in self.df.dtypes:
            dtype_name = str(dtype)
            dtype_summary[dtype_name] = dtype_summary.get(dtype_name, 0) + 1
        
        # Создаем простой DataFrame с базовыми типами
        dtype_info = pd.DataFrame({
            'Тип данных': list(dtype_summary.keys()),
            'Количество': list(dtype_summary.values())
        })
        
        st.dataframe(dtype_info, width='stretch')
    
    def get_data_overview(self):
        """Получение обзора данных"""
        return {
            'rows': self.df.shape[0],
            'columns': self.df.shape[1],
            'missing_total': self.df.isnull().sum().sum(),
            'duplicates': self.df.duplicated().sum(),
            'numeric_cols': self.df.select_dtypes(include=['number']).columns.tolist(),
            'categorical_cols': self.df.select_dtypes(include=['object', 'category']).columns.tolist(),
            'datetime_cols': self.df.select_dtypes(include=['datetime64']).columns.tolist()
        }