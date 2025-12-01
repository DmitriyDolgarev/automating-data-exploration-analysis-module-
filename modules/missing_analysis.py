"""Модуль анализа пропущенных значений"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

class MissingAnalysis:
    def __init__(self, df):
        self.df = df
    
    def analyze_missing_values(self):
        """Анализ пропущенных значений"""
        st.subheader("Анализ пропущенных значений")
        
        if self.df.isnull().sum().sum() == 0:
            st.success("В данных нет пропущенных значений!")
            return
        
        # Матрица пропущенных значений
        self._plot_missing_matrix()
        
        # Статистика пропусков
        self._display_missing_stats()
    
    def _plot_missing_matrix(self):
        """Визуализация матрицы пропущенных значений"""
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(self.df.isnull(), yticklabels=False, cbar=True, cmap='viridis', ax=ax)
        ax.set_title('Матрица пропущенных значений')
        st.pyplot(fig)
    
    def _display_missing_stats(self):
        """Отображение статистики пропусков"""
        missing_stats = pd.DataFrame({
            'Столбец': self.df.columns,
            'Пропуски': self.df.isnull().sum().values,
            'Доля пропусков (%)': (self.df.isnull().sum().values / len(self.df) * 100).round(2)
        })
        missing_stats = missing_stats[missing_stats['Пропуски'] > 0].sort_values('Доля пропусков (%)', ascending=False)
        
        st.write("**Статистика пропусков по столбцам:**")
        st.dataframe(missing_stats, use_container_width=True)
        
        # Анализ критических пропусков
        self._analyze_critical_missing(missing_stats)
    
    def _analyze_critical_missing(self, missing_stats):
        """Анализ критических пропусков"""
        high_missing = missing_stats[missing_stats['Доля пропусков (%)'] > 50]
        if not high_missing.empty:
            st.warning(
                f"В столбцах {', '.join(high_missing['Столбец'].tolist())} "
                f"более 50% пропущенных значений!"
            )