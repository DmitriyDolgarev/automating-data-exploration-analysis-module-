"""Модуль для анализа выбросов - только Box Plot"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

class OutlierAnalysis:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    def analyze_outliers(self):
        """Основной метод анализа выбросов - только Box Plot"""
        st.subheader("Анализ выбросов - Box Plot диаграммы")
        
        if not self.numeric_cols:
            st.warning("В данных нет числовых признаков для анализа выбросов")
            return
        
        # Статистика выбросов
        self._display_outlier_statistics()

        # Выбор столбца
        selected_col = st.selectbox(
            "Выберите столбец для анализа:",
            self.numeric_cols,
            key="single_boxplot_select"
        )
        
        if (selected_col):
            # Отображение Box Plot
            st.write(f"### Box Plot диаграмма для столбца {selected_col}")
            self._display_boxplots_grid(selected_col, "Вертикальная", True)
    
    def _display_outlier_statistics(self):
        """Отображение статистики по выбросам"""
        stats_data = []
        
        for col in self.numeric_cols:
            # Рассчитываем статистику
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Находим выбросы
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            n_outliers = outliers.shape[0]
            perc_outliers = (n_outliers / len(self.df)) * 100 if len(self.df) > 0 else 0
            
            # Рассчитываем Z-score выбросов
            outliers_vals = outliers[col].values if n_outliers > 0 else []
            max_z_score = max(abs(outliers_vals - self.df[col].mean()) / self.df[col].std()) if n_outliers > 0 else 0
            
            stats_data.append({
                'Столбец': col,
                'Выбросы': n_outliers,
                '% выбросов': f"{perc_outliers:.1f}%",
                'Медиана': f"{self.df[col].median():.2f}",
                'IQR': f"{iqr:.2f}",
                'Границы': f"[{lower_bound:.2f}, {upper_bound:.2f}]",
                'Max Z-score': f"{max_z_score:.1f}" if n_outliers > 0 else "0.0"
            })
        
        # Сортируем по количеству выбросов
        stats_df = pd.DataFrame(stats_data)
        stats_df = stats_df.sort_values('Выбросы', ascending=False)
        
        # Отображаем таблицу
        st.dataframe(
            stats_df,
            width='stretch',
            hide_index=True,
            column_config={
                'Столбец': st.column_config.TextColumn(width="medium"),
                'Выбросы': st.column_config.NumberColumn(format="%d"),
                '% выбросов': st.column_config.TextColumn(width="small"),
                'Медиана': st.column_config.NumberColumn(format="%.2f"),
                'IQR': st.column_config.NumberColumn(format="%.2f"),
                'Границы': st.column_config.TextColumn(width="medium"),
                'Max Z-score': st.column_config.NumberColumn(format="%.1f")
            }
        )
    
    def _display_boxplots_grid(self, column_name, orientation="Вертикальная", show_points=True):
        """Отображение Box Plot диаграммы"""
        
        # Создаем Box Plot
        fig = go.Figure()
                
        # Темная цветовая схема для контраста
        box_color = 'rgb(70, 130, 180)'  # SteelBlue
        median_color = 'rgb(220, 20, 60)'  # Crimson
        line_color = 'rgb(30, 30, 30)'  # Темно-серый

        # Вертикальный Box Plot
        fig.add_trace(go.Box(
            y=self.df[column_name].dropna(),
            name=column_name,
            boxpoints='outliers' if show_points else False,
            marker_color=box_color,
            line_color=line_color,
            fillcolor='rgba(70, 130, 180, 0.5)',
            whiskerwidth=0.2
        ))
                    
        # Настраиваем layout с темными цветами текста
        fig.update_layout(
            title={
                'text': f"{column_name}",
                'y': 0.95,
                'x': 0.5,
                'xanchor': 'center',
                'yanchor': 'top',
                'font': dict(size=14, color='black')
            },
            yaxis_title="Значения",
            yaxis_title_font_color="black",
            yaxis_tickfont_color="black",
            xaxis_tickfont_color="black",
            height=400,
            margin=dict(l=40, r=20, t=60, b=40),
            showlegend=False,
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
                    
        # Добавляем горизонтальные линии для статистики
        q1 = self.df[column_name].quantile(0.25)
        median = self.df[column_name].median()
        q3 = self.df[column_name].quantile(0.75)
                    
        fig.add_hline(y=median, line_dash="dash", line_color=median_color, opacity=0.7)
        fig.add_hline(y=q1, line_dash="dot", line_color="green", opacity=0.5)
        fig.add_hline(y=q3, line_dash="dot", line_color="green", opacity=0.5)

        # Отображаем статистику под диаграммой
        self._display_column_stats(column_name)
                
        # Показываем диаграмму
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        """
        for idx, col_name in enumerate(columns):
            with cols[idx % n_cols]:
                # Создаем Box Plot
                fig = go.Figure()
                
                # Темная цветовая схема для контраста
                box_color = 'rgb(70, 130, 180)'  # SteelBlue
                median_color = 'rgb(220, 20, 60)'  # Crimson
                line_color = 'rgb(30, 30, 30)'  # Темно-серый
                
                if orientation == "Вертикальная":
                    # Вертикальный Box Plot
                    fig.add_trace(go.Box(
                        y=self.df[col_name].dropna(),
                        name=col_name,
                        boxpoints='outliers' if show_points else False,
                        marker_color=box_color,
                        line_color=line_color,
                        fillcolor='rgba(70, 130, 180, 0.5)',
                        whiskerwidth=0.2
                    ))
                    
                    # Настраиваем layout с темными цветами текста
                    fig.update_layout(
                        title={
                            'text': f"{col_name}",
                            'y': 0.95,
                            'x': 0.5,
                            'xanchor': 'center',
                            'yanchor': 'top',
                            'font': dict(size=14, color='black')
                        },
                        yaxis_title="Значения",
                        yaxis_title_font_color="black",
                        yaxis_tickfont_color="black",
                        xaxis_tickfont_color="black",
                        height=400,
                        margin=dict(l=40, r=20, t=60, b=40),
                        showlegend=False,
                        paper_bgcolor='white',
                        plot_bgcolor='white'
                    )
                    
                    # Добавляем горизонтальные линии для статистики
                    q1 = self.df[col_name].quantile(0.25)
                    median = self.df[col_name].median()
                    q3 = self.df[col_name].quantile(0.75)
                    
                    fig.add_hline(y=median, line_dash="dash", line_color=median_color, opacity=0.7)
                    fig.add_hline(y=q1, line_dash="dot", line_color="green", opacity=0.5)
                    fig.add_hline(y=q3, line_dash="dot", line_color="green", opacity=0.5)
                    
                else:
                    # Горизонтальный Box Plot
                    fig.add_trace(go.Box(
                        x=self.df[col_name].dropna(),
                        name=col_name,
                        boxpoints='outliers' if show_points else False,
                        marker_color=box_color,
                        line_color=line_color,
                        fillcolor='rgba(70, 130, 180, 0.5)',
                        orientation='h',
                        whiskerwidth=0.2
                    ))
                    
                    # Настраиваем layout с темными цветами текста
                    fig.update_layout(
                        title={
                            'text': f"{col_name}",
                            'y': 0.95,
                            'x': 0.5,
                            'xanchor': 'center',
                            'yanchor': 'top',
                            'font': dict(size=14, color='black')
                        },
                        xaxis_title="Значения",
                        xaxis_title_font_color="black",
                        xaxis_tickfont_color="black",
                        yaxis_tickfont_color="black",
                        height=300,
                        margin=dict(l=40, r=20, t=60, b=40),
                        showlegend=False,
                        paper_bgcolor='white',
                        plot_bgcolor='white'
                    )
                    
                    # Добавляем вертикальные линии для статистики
                    q1 = self.df[col_name].quantile(0.25)
                    median = self.df[col_name].median()
                    q3 = self.df[col_name].quantile(0.75)
                    
                    fig.add_vline(x=median, line_dash="dash", line_color=median_color, opacity=0.7)
                    fig.add_vline(x=q1, line_dash="dot", line_color="green", opacity=0.5)
                    fig.add_vline(x=q3, line_dash="dot", line_color="green", opacity=0.5)
                
                # Отображаем статистику под диаграммой
                self._display_column_stats(col_name)
                
                # Показываем диаграмму
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})
            """
    
    def _display_column_stats(self, col_name):
        """Отображение статистики для конкретного столбца"""
        data = self.df[col_name].dropna()
        
        if len(data) == 0:
            st.caption("Нет данных для отображения")
            return
        
        # Основные статистики
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
        min_val = data.min()
        max_val = data.max()
        
        # Статистики для выбросов
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Подсчет выбросов
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        n_outliers = len(outliers)
        perc_outliers = (n_outliers / len(data)) * 100
        
        # Используем Streamlit native компоненты вместо HTML для лучшей совместимости
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Основные:**")
            st.markdown(f"Среднее: `{mean_val:.2f}`")
            st.markdown(f"Медиана: `{median_val:.2f}`")
            st.markdown(f"Std: `{std_val:.2f}`")
        
        with col2:
            st.markdown("**Границы:**")
            st.markdown(f"Min: `{min_val:.2f}`")
            st.markdown(f"Q1: `{q1:.2f}`")
            st.markdown(f"Q3: `{q3:.2f}`")
            st.markdown(f"Max: `{max_val:.2f}`")
        
        with col3:
            st.markdown("**Выбросы:**")
            st.markdown(f"Кол-во: `{n_outliers}`")
            st.markdown(f"%: `{perc_outliers:.1f}%`")
            st.markdown(f"IQR: `{iqr:.2f}`")