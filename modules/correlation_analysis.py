"""Модуль анализа корреляций"""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

class CorrelationAnalysis:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    def analyze_correlations(self):
        """Анализ корреляций"""
        if len(self.numeric_cols) < 2:
            st.info("ℹДля анализа корреляций нужно как минимум 2 числовых столбца")
            return
            
        st.subheader("Анализ корреляций")
        
        # Матрица корреляций
        self._plot_correlation_heatmap()
        
        # Анализ сильных корреляций
        self._analyze_strong_correlations()
        
        # Scatter plot для анализа взаимосвязей
        self._plot_scatter_analysis()
    
    def _plot_correlation_heatmap(self):
        """Построение тепловой карты корреляций"""
        corr_matrix = self.df[self.numeric_cols].corr()

        # Округляем значения для отображения
        corr_values_display = corr_matrix.round(2).values
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu_r',
            zmin=-1,
            zmax=1,
            hoverongaps=False, 
            text=corr_values_display,  # Добавляем текст для отображения
            texttemplate='%{text}',    # Шаблон для отображения текста
            textfont={"size": 12},     # Размер шрифта
        ))
        fig.update_layout(title='Матрица корреляций (Heatmap)')
        st.plotly_chart(fig, use_container_width=True)
    
    def _analyze_strong_correlations(self):
        """Анализ сильных корреляций"""
        corr_matrix = self.df[self.numeric_cols].corr()
        strong_correlations = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    strong_correlations.append({
                        'Признак 1': corr_matrix.columns[i],
                        'Признак 2': corr_matrix.columns[j],
                        'Корреляция': round(corr_value, 3)
                    })
        
        if strong_correlations:
            st.write("**Сильные корреляции (|r| > 0.7):**")
            strong_corr_df = pd.DataFrame(strong_correlations)
            st.dataframe(strong_corr_df, use_container_width=True)
            
            self._generate_correlation_insights(strong_correlations)
    
    def _generate_correlation_insights(self, correlations):
        """Генерация инсайтов по корреляциям"""
        for corr in correlations:
            if corr['Корреляция'] > 0.7:
                st.info(
                    f"Наблюдается сильная положительная корреляция между "
                    f"{corr['Признак 1']} и {corr['Признак 2']} (r = {corr['Корреляция']})"
                )
            elif corr['Корреляция'] < -0.7:
                st.info(
                    f"Наблюдается сильная отрицательная корреляция между "
                    f"{corr['Признак 1']} и {corr['Признак 2']} (r = {corr['Корреляция']})"
                )
    
    def _plot_scatter_analysis(self):
        """Scatter plot для анализа взаимосвязей"""
        if len(self.numeric_cols) >= 2:
            col1, col2 = st.columns(2)
            with col1:
                x_feature = st.selectbox("Выберите признак X:", self.numeric_cols, key='scatter_x')
            with col2:
                y_feature = st.selectbox("Выберите признак Y:", self.numeric_cols, key='scatter_y')
            
            if x_feature != y_feature:
                fig = px.scatter(self.df, x=x_feature, y=y_feature,
                               title=f'Scatter plot: {x_feature} vs {y_feature}',
                               trendline='ols')
                st.plotly_chart(fig, use_container_width=True)