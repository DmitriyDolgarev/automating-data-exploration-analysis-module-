"""Модуль анализа числовых данных"""
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

class NumericAnalysis:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    def analyze_numeric_features(self):
        """Анализ числовых признаков"""
        if not self.numeric_cols:
            st.info("ℹВ данных нет числовых столбцов для анализа")
            return
            
        st.subheader("Анализ числовых признаков")
        
        # Описательная статистика
        self._display_descriptive_stats()
        
        # Детальный анализ выбранного столбца
        self._detailed_column_analysis()
    
    def _display_descriptive_stats(self):
        """Отображение описательной статистики"""
        st.write("**Описательная статистика:**")
        desc_stats = self.df[self.numeric_cols].describe().T
        desc_stats['mode'] = [self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else np.nan 
                            for col in self.numeric_cols]
        desc_stats['variance'] = [self.df[col].var() for col in self.numeric_cols]
        desc_stats['skewness'] = [self.df[col].skew() for col in self.numeric_cols]
        st.dataframe(desc_stats, use_container_width=True)
    
    def _detailed_column_analysis(self):
        """Детальный анализ выбранного числового столбца"""
        selected_num_col = st.selectbox(
            "Выберите числовой столбец для детального анализа:", 
            self.numeric_cols
        )
        
        if selected_num_col:
            col1, col2 = st.columns(2)
            
            with col1:
                self._plot_histogram(selected_num_col)
            
    
    def _plot_histogram(self, column):
        """Построение гистограммы"""
        fig = px.histogram(self.df, x=column, 
                         title=f'Распределение {column}',
                         marginal='box')
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_boxplot(self, column):
        """Построение box plot"""
        fig = px.box(self.df, y=column, 
                   title=f'Box plot {column}')
        st.plotly_chart(fig, use_container_width=True)