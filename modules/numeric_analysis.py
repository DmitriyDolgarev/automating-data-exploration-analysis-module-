"""Модуль анализа числовых данных"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

class NumericAnalysis:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    def analyze_numeric_features(self):
        """Анализ числовых признаков"""
        if not self.numeric_cols:
            st.info("В данных нет числовых столбцов для анализа")
            return
            
        st.subheader("Анализ числовых признаков")
        
        # Описательная статистика
        self._display_descriptive_stats()
        
        # Детальный анализ выбранного столбца
        self._detailed_column_analysis()
        
        # Проверка нормальности распределений
        self._check_normality()
    
    def _display_descriptive_stats(self):
        """Отображение описательной статистики"""
        st.write("**Описательная статистика:**")
        desc_stats = self.df[self.numeric_cols].describe().T
        desc_stats['mode'] = [self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else np.nan 
                            for col in self.numeric_cols]
        desc_stats['variance'] = [self.df[col].var() for col in self.numeric_cols]
        desc_stats['skewness'] = [self.df[col].skew() for col in self.numeric_cols]
        desc_stats['kurtosis'] = [self.df[col].kurtosis() for col in self.numeric_cols]
        desc_stats['IQR'] = [self.df[col].quantile(0.75) - self.df[col].quantile(0.25) 
                           for col in self.numeric_cols]
        
        # Форматирование
        desc_stats = desc_stats.round(3)
        st.dataframe(desc_stats, width='stretch')
    
    def _detailed_column_analysis(self):
        """Детальный анализ выбранного числового столбца"""
        selected_num_col = st.selectbox(
            "Выберите числовой столбец для детального анализа:", 
            self.numeric_cols
        )
        
        if selected_num_col:
            col1, col2 = st.columns(2)
            
            with col1:
                self._plot_histogram_with_kde(selected_num_col)
            
            with col2:
                self._plot_boxplot(selected_num_col)
    
    def _plot_histogram_with_kde(self, column):
        """Построение гистограммы с KDE"""
        fig = px.histogram(self.df, x=column, 
                         title=f'Распределение {column}',
                         marginal='box',
                         nbins=50,
                         opacity=0.7)
        
        # Добавляем KDE
        fig.update_traces(opacity=0.75)
        
        # Добавляем нормальное распределение
        x = np.linspace(self.df[column].min(), self.df[column].max(), 100)
        y = stats.norm.pdf(x, self.df[column].mean(), self.df[column].std())
        
        # Масштабируем для отображения на гистограмме
        y_scaled = y * len(self.df) * (self.df[column].max() - self.df[column].min()) / 50
        
        fig.add_trace(go.Scatter(
            x=x, y=y_scaled,
            mode='lines',
            name='Нормальное распределение',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            xaxis_title=column,
            yaxis_title='Частота',
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_boxplot(self, column):
        """Построение box plot"""
        fig = px.box(self.df, y=column, 
                   title=f'Box plot {column}',
                   points='all')
        
        # Добавляем статистики
        stats_text = f"""
        Медиана: {self.df[column].median():.2f}<br>
        Q1: {self.df[column].quantile(0.25):.2f}<br>
        Q3: {self.df[column].quantile(0.75):.2f}<br>
        IQR: {self.df[column].quantile(0.75) - self.df[column].quantile(0.25):.2f}
        """
        
        fig.add_annotation(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text=stats_text,
            showarrow=False,
            align="left",
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
            borderpad=4
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _check_normality(self):
        """Проверка нормальности распределений"""
        st.write("**Проверка нормальности распределений:**")
        
        normality_results = []
        
        for col in self.numeric_cols:
            # Тест Шапиро-Уилка (для выборок < 5000)
            data = self.df[col].dropna()
            
            if len(data) < 5000:
                stat, p_value = stats.shapiro(data)
                test_name = "Shapiro-Wilk"
            else:
                stat, p_value = stats.kstest(data, 'norm', 
                                           args=(data.mean(), data.std()))
                test_name = "Kolmogorov-Smirnov"
            
            # Тест на эксцесс и асимметрию
            skewness = stats.skew(data)
            kurtosis = stats.kurtosis(data)
            
            normality_results.append({
                'Признак': col,
                'Тест': test_name,
                'Статистика': round(stat, 4),
                'p-value': round(p_value, 4),
                'Асимметрия': round(skewness, 4),
                'Эксцесс': round(kurtosis, 4),
                'Нормальное?': 'Да' if p_value > 0.05 else 'Нет'
            })
        
        normality_df = pd.DataFrame(normality_results)
        st.dataframe(normality_df, width='stretch')