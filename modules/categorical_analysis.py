"""Модуль анализа категориальных данных"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

class CategoricalAnalysis:
    def __init__(self, df):
        self.df = df
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    def analyze_categorical_features(self):
        """Анализ категориальных признаков"""
        if not self.categorical_cols:
            st.info("ℹ️ В данных нет категориальных столбцов для анализа")
            return
            
        st.subheader("📊 Анализ категориальных признаков")
        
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
            
            col3, col4 = st.columns(2)
            
            with col3:
                self._plot_value_counts(selected_cat_col)
            
            with col4:
                self._plot_histogram_for_categorical(selected_cat_col)
            
            self._display_categorical_stats(selected_cat_col)
    
    def _plot_bar_chart(self, column):
        """Построение столбчатой диаграммы (bar chart)"""
        value_counts = self.df[column].value_counts().head(15)
        
        fig = px.bar(
            x=value_counts.index,
            y=value_counts.values,
            title=f'Топ-15 значений в столбце "{column}"',
            labels={'x': column, 'y': 'Количество'},
            color=value_counts.values,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_pie_chart(self, column):
        """Построение круговой диаграммы"""
        # Берем топ-10 значений, остальное объединяем в "Другие"
        value_counts = self.df[column].value_counts()
        
        if len(value_counts) > 10:
            top_values = value_counts.head(10)
            others_sum = value_counts[10:].sum()
            
            top_values = pd.concat([
                top_values,
                pd.Series([others_sum], index=['Другие'])
            ])
        else:
            top_values = value_counts
        
        fig = px.pie(
            values=top_values.values,
            names=top_values.index,
            title=f'Распределение значений в "{column}"',
            hole=0.3  # Кольцевая диаграмма
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_value_counts(self, column):
        """Построение графика количества значений"""
        value_counts = self.df[column].value_counts()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=value_counts.index,
            y=value_counts.values,
            mode='lines+markers',
            name='Количество',
            line=dict(color='blue', width=2),
            marker=dict(size=8, color='red')
        ))
        
        fig.update_layout(
            title=f'Количество каждого значения в "{column}"',
            xaxis_title='Значения',
            yaxis_title='Количество',
            height=350,
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_histogram_for_categorical(self, column):
        """Гистограмма для категориальных данных (правильный вариант)"""
        # Для категориальных данных используем bar chart с частотой
        value_counts = self.df[column].value_counts().head(20)
        
        # Создаем гистограмму (но это фактически bar chart)
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=self.df[column],
            nbinsx=min(20, len(value_counts)),  # Ограничиваем количество бинов
            name=column,
            marker_color='lightblue',
            opacity=0.7
        ))
        
        fig.update_layout(
            title=f'Распределение значений в "{column}"',
            xaxis_title=column,
            yaxis_title='Частота',
            height=350,
            bargap=0.1  # Расстояние между столбцами
        )
        
        # Добавляем линию плотности (KDE для категориальных не применим)
        fig.add_trace(go.Scatter(
            x=value_counts.index,
            y=value_counts.values,
            mode='lines',
            name='Тренд',
            line=dict(color='red', width=2)
        ))
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _display_categorical_stats(self, column):
        """Отображение статистики по категориальному признаку"""
        st.write("**📋 Статистика по категориальному признаку:**")
        
        # Получаем значения
        unique_count = self.df[column].nunique()
        
        mode_result = self.df[column].mode()
        most_frequent = mode_result[0] if len(mode_result) > 0 else 'N/A'
        
        value_counts = self.df[column].value_counts()
        freq_most_frequent = value_counts.iloc[0] if len(value_counts) > 0 else 0
        
        # Вычисляем дополнительные статистики
        total_count = len(self.df[column].dropna())
        missing_count = self.df[column].isnull().sum()
        missing_percentage = (missing_count / len(self.df)) * 100
        
        # Дополнительные метрики
        entropy = self._calculate_entropy(column)
        cardinality_ratio = unique_count / total_count if total_count > 0 else 0
        
        # Создаем таблицу статистики
        stats_data = {
            'Метрика': [
                'Уникальные значения',
                'Самое частое значение',
                'Частота самого частого',
                'Количество пропусков',
                'Доля пропусков (%)',
                'Энтропия (разнообразие)',
                'Кардинальность (отношение)'
            ],
            'Значение': [
                str(int(unique_count)),  # Преобразуем в int, затем в str
                str(most_frequent),
                str(int(freq_most_frequent)),  # Преобразуем в int, затем в str
                str(int(missing_count)),  # Преобразуем в int, затем в str
                f"{missing_percentage:.2f}%",
                f"{entropy:.3f}",
                f"{cardinality_ratio:.3f}"
            ]
        }
        
        cat_stats = pd.DataFrame(stats_data)
        st.dataframe(cat_stats, width='stretch')
    
    def _calculate_entropy(self, column):
        """Расчет энтропии для категориального признака"""
        import numpy as np
        
        value_counts = self.df[column].value_counts(normalize=True)
        entropy = -np.sum(value_counts * np.log2(value_counts + 1e-10))  # +1e-10 для избежания log(0)
        
        return entropy