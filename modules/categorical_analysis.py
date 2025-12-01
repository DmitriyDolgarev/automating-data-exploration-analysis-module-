"""Модуль анализа категориальных данных"""
import pandas as pd
import plotly.express as px
import streamlit as st

class CategoricalAnalysis:
    def __init__(self, df):
        self.df = df
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    def analyze_categorical_features(self):
        """Анализ категориальных признаков"""
        if not self.categorical_cols:
            st.info("ℹВ данных нет категориальных столбцов для анализа")
            return
            
        st.subheader("Анализ категориальных признаков")
        
        selected_cat_col = st.selectbox(
            "Выберите категориальный столбец для анализа:", 
            self.categorical_cols
        )
        
        if selected_cat_col:
            col1, col2 = st.columns(2)
            
            with col1:
                self._plot_bar_chart(selected_cat_col)
            
            with col2:
                self._plot_pie_chart(selected_cat_col)
            
            self._display_categorical_stats(selected_cat_col)
    
    def _plot_bar_chart(self, column):
        """Построение столбчатой диаграммы"""
        value_counts = self.df[column].value_counts().head(10)
        fig = px.bar(x=value_counts.index, y=value_counts.values,
                   title=f'Топ-10 значений в {column}',
                   labels={'x': column, 'y': 'Количество'})
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_pie_chart(self, column):
        """Построение круговой диаграммы"""
        top_values = self.df[column].value_counts().head(8)
        fig = px.pie(values=top_values.values, names=top_values.index,
                   title=f'Распределение {column} (топ-8)')
        st.plotly_chart(fig, use_container_width=True)
    
    def _display_categorical_stats(self, column):
        """Отображение статистики по категориальному признаку"""
        st.write("**Статистика по категориальному признаку:**")
        cat_stats = pd.DataFrame({
            'Метрика': ['Уникальные значения', 'Самое частое значение', 'Частота самого частого значения'],
            'Значение': [
                self.df[column].nunique(),
                self.df[column].mode()[0] if len(self.df[column].mode()) > 0 else 'N/A',
                self.df[column].value_counts().iloc[0] if len(self.df[column].value_counts()) > 0 else 0
            ]
        })
        st.dataframe(cat_stats, use_container_width=True)