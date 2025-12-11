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
            st.info("Для анализа корреляций нужно как минимум 2 числовых столбца")
            return
            
        st.subheader("Анализ корреляций")
        
        # Выбор целевой переменной
        if len(self.numeric_cols) > 1:
            target_col = st.selectbox(
                "Выберите целевую переменную для анализа корреляций:",
                self.numeric_cols,
                key='target_correlation'
            )
            
            if target_col:
                # Корреляции с целевой переменной
                self._analyze_target_correlations(target_col)
        
        # Матрица корреляций
        self._plot_correlation_heatmap()
        
        # Анализ сильных корреляций
        self._analyze_strong_correlations()
        
        # Scatter plot для анализа взаимосвязей
        self._plot_scatter_analysis()
    
    def _analyze_target_correlations(self, target_col):
        """Анализ корреляций с целевой переменной"""
        # Вычисляем корреляции с целевой переменной
        correlations = {}
        for col in self.numeric_cols:
            if col != target_col:
                corr = self.df[col].corr(self.df[target_col])
                correlations[col] = corr
        
        # Сортируем по абсолютному значению
        sorted_correlations = dict(sorted(correlations.items(), 
                                         key=lambda x: abs(x[1]), 
                                         reverse=True))
        
        # Создаем DataFrame
        target_corr_df = pd.DataFrame({
            'Признак': sorted_correlations.keys(),
            'Корреляция с целевой': [round(val, 3) for val in sorted_correlations.values()],
            'Тип': ['Положительная' if val > 0 else 'Отрицательная' for val in sorted_correlations.values()]
        })
        
        st.write(f"**Корреляции с целевой переменной ({target_col}):**")
        st.dataframe(target_corr_df, width='stretch')
        
        # Визуализация топ-10 корреляций
        top_10 = dict(list(sorted_correlations.items())[:10])
        
        fig = px.bar(
            x=list(top_10.keys()),
            y=list(top_10.values()),
            title=f'Топ-10 признаков по корреляции с {target_col}',
            labels={'x': 'Признак', 'y': 'Корреляция'},
            color=list(top_10.values()),
            color_continuous_scale='RdBu_r',
            range_color=[-1, 1]
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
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
        fig.update_layout(
            title='Матрица корреляций (Heatmap)',
            height=600
        )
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
            st.dataframe(strong_corr_df, width='stretch')
            
            self._generate_correlation_insights(strong_correlations)
    
    def _generate_correlation_insights(self, correlations):
        """Генерация выводов по корреляциям"""
        for corr in correlations:
            if corr['Корреляция'] > 0.7:
                st.info(
                    f"**Положительная корреляция:** {corr['Признак 1']} и {corr['Признак 2']} "
                    f"(r = {corr['Корреляция']}) - рост одного признака сопровождается ростом другого"
                )
            elif corr['Корреляция'] < -0.7:
                st.info(
                    f"**Отрицательная корреляция:** {corr['Признак 1']} и {corr['Признак 2']} "
                    f"(r = {corr['Корреляция']}) - рост одного признака сопровождается падением другого"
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
                # Вычисляем корреляцию
                correlation = self.df[x_feature].corr(self.df[y_feature])
                
                fig = px.scatter(self.df, x=x_feature, y=y_feature,
                               title=f'Scatter plot: {x_feature} vs {y_feature} (r = {correlation:.3f})',
                               trendline='ols',
                               opacity=0.6)
                
                # Добавляем информацию о корреляции
                fig.add_annotation(
                    x=0.02,
                    y=0.98,
                    xref="paper",
                    yref="paper",
                    text=f"r = {correlation:.3f}",
                    showarrow=False,
                    bgcolor="black",
                    bordercolor="black",
                    borderwidth=1,
                    borderpad=4
                )
                
                st.plotly_chart(fig, use_container_width=True)