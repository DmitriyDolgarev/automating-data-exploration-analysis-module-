"""Модуль анализа пропущенных значений"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import streamlit as st
import numpy as np

class MissingAnalysis:
    def __init__(self, df):
        self.df = df
    
    def analyze_missing_values(self):
        """Анализ пропущенных значений"""
        st.subheader("Анализ пропущенных значений")
        
        total_missing = self.df.isnull().sum().sum()
        if total_missing == 0:
            st.success("В данных нет пропущенных значений!")
            return
        
        st.warning(f"Общее количество пропусков: {total_missing}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Матрица пропущенных значений
            self._plot_missing_matrix()
        
        with col2:
            # Bar chart пропусков
            self._plot_missing_bar_chart()
        
        # Статистика пропусков
        self._display_missing_stats()
        
        # Heatmap с цифрами
        self._plot_missing_heatmap_with_numbers()
    
    def _plot_missing_matrix(self):
        """Визуализация матрицы пропущенных значений"""
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(self.df.isnull(), yticklabels=False, cbar=True, 
                   cmap='viridis', ax=ax)
        ax.set_title('Матрица пропущенных значений', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
    
    def _plot_missing_bar_chart(self):
        """Bar chart пропусков"""
        missing_stats = self.df.isnull().sum()
        missing_stats = missing_stats[missing_stats > 0]
        
        if len(missing_stats) > 0:
            fig = px.bar(
                x=missing_stats.index,
                y=missing_stats.values,
                title='Количество пропусков по столбцам',
                labels={'x': 'Столбцы', 'y': 'Количество пропусков'},
                color=missing_stats.values,
                color_continuous_scale='viridis'
            )
            fig.update_layout(
                xaxis_tickangle=-45,
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def _plot_missing_heatmap_with_numbers(self):
        """Heatmap пропусков с цифрами"""
        missing_percentage = (self.df.isnull().sum() / len(self.df) * 100).round(2)
        missing_percentage = missing_percentage[missing_percentage > 0]
        
        if len(missing_percentage) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Преобразуем в матрицу для heatmap
            missing_matrix = self.df[missing_percentage.index].isnull().astype(int)
            
            # Создаем heatmap
            sns.heatmap(missing_matrix, cmap='YlOrRd', cbar_kws={'label': 'Пропуск (1=Да)'}, ax=ax)
            
            # Добавляем цифры (процент пропусков)
            for i, col in enumerate(missing_percentage.index):
                ax.text(i + 0.5, -0.5, f'{missing_percentage[col]}%', 
                       ha='center', va='center', fontsize=10, fontweight='bold')
            
            ax.set_title('Heatmap пропусков с процентами', fontsize=14, fontweight='bold')
            ax.set_xlabel('Столбцы')
            ax.set_ylabel('Строки')
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
    
    def _display_missing_stats(self):
        """Отображение статистики пропусков"""
        missing_stats = pd.DataFrame({
            'Столбец': self.df.columns,
            'Пропуски': self.df.isnull().sum().values,
            'Доля пропусков (%)': (self.df.isnull().sum().values / len(self.df) * 100).round(2),
            'Тип данных': self.df.dtypes.values
        })
        missing_stats = missing_stats[missing_stats['Пропуски'] > 0].sort_values('Доля пропусков (%)', ascending=False)
        
        st.write("**Статистика пропусков по столбцам:**")
        st.dataframe(missing_stats, width='stretch')
        
        # Анализ критических пропусков
        self._analyze_critical_missing(missing_stats)
    
    def _analyze_critical_missing(self, missing_stats):
        """Анализ критических пропусков"""
        high_missing = missing_stats[missing_stats['Доля пропусков (%)'] > 50]
        medium_missing = missing_stats[(missing_stats['Доля пропусков (%)'] > 20) & 
                                      (missing_stats['Доля пропусков (%)'] <= 50)]
        
        if not high_missing.empty:
            st.error(
                f"**Критические пропуски:** В столбцах {', '.join(high_missing['Столбец'].tolist())} "
                f"более 50% пропущенных значений! Рекомендуется удалить эти столбцы."
            )
        
        if not medium_missing.empty:
            st.warning(
                f"**Значительные пропуски:** В столбцах {', '.join(medium_missing['Столбец'].tolist())} "
                f"от 20% до 50% пропусков. Требуют особого внимания при обработке."
            )