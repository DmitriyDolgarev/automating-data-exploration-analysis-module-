"""Модуль для анализа выбросов - только Box Plot"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

class OutlierAnalysisTest:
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
        with st.expander("Статистика выбросов по столбцам", expanded=True):
            self._display_outlier_statistics()
        
        self._display_single_boxplot()
    
    def _display_all_boxplots(self):
        """Отображение Box Plot для всех столбцов"""
        # Разбивка по страницам если много столбцов
        if len(self.numeric_cols) > 6:
            items_per_page = 6
            total_pages = (len(self.numeric_cols) + items_per_page - 1) // items_per_page
            
            page = st.number_input(
                "Страница",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1
            )
            
            start_idx = (page - 1) * items_per_page
            end_idx = min(page * items_per_page, len(self.numeric_cols))
            current_cols = self.numeric_cols[start_idx:end_idx]
            
            st.caption(f"Страница {page} из {total_pages} (столбцы {start_idx+1}-{end_idx} из {len(self.numeric_cols)})")
        else:
            current_cols = self.numeric_cols
        
        # Отображение Box Plot
        st.write("### Box Plot диаграммы - Все столбцы")
        
        # Настройки отображения
        col1, col2 = st.columns(2)
        with col1:
            orientation = st.selectbox(
                "Ориентация:",
                ["Вертикальная", "Горизонтальная"],
                key="all_orientation"
            )
        with col2:
            show_points = st.checkbox("Показать выбросы как точки", value=True, key="all_show_points")
        
        self._display_boxplots_grid(current_cols, orientation, show_points)
    
    def _display_single_boxplot(self):
        """Отображение Box Plot для выбранного столбца"""
        st.write("### Box Plot - Выбранный столбец")
        
        # Выбор столбца
        selected_col = st.selectbox(
            "Выберите столбец для анализа:",
            self.numeric_cols,
            key="single_boxplot_select"
        )
        
        if selected_col:
            # Настройки отображения
            col1, col2, col3 = st.columns(3)
            with col1:
                orientation = st.selectbox(
                    "Ориентация:",
                    ["Вертикальная", "Горизонтальная"],
                    key="single_orientation"
                )
            with col2:
                show_points = st.selectbox(
                    "Тип отображения точек:",
                    ["outliers", "suspectedoutliers", "all", False],
                    format_func=lambda x: {
                        "outliers": "Только выбросы",
                        "suspectedoutliers": "Подозрительные выбросы",
                        "all": "Все точки",
                        False: "Без точек"
                    }[x],
                    key="single_points_type"
                )
            with col3:
                show_stats = st.checkbox("Показать детальную статистику", value=True, key="single_show_stats")
            
            # Отображение Box Plot
            self._display_single_boxplot_detailed(selected_col, orientation, show_points, show_stats)
    
    def _display_single_boxplot_detailed(self, column, orientation="Вертикальная", 
                                        boxpoints="outliers", show_stats=True):
        """Детальное отображение Box Plot для одного столбца"""
        
        # Создаем Box Plot
        fig = go.Figure()
        
        # Цветовая схема
        box_color = 'rgb(70, 130, 180)'  # SteelBlue
        median_color = 'rgb(220, 20, 60)'  # Crimson
        line_color = 'rgb(30, 30, 30)'  # Темно-серый
        
        if orientation == "Вертикальная":
            # Вертикальный Box Plot
            fig.add_trace(go.Box(
                y=self.df[column].dropna(),
                name=column,
                boxpoints=boxpoints,
                marker_color=box_color,
                line_color=line_color,
                fillcolor='rgba(70, 130, 180, 0.5)',
                whiskerwidth=0.2,
                jitter=0.3 if boxpoints == "all" else 0.5
            ))
            
            fig.update_layout(
                title={
                    'text': f"Box Plot: {column}",
                    'y': 0.95,
                    'x': 0.5,
                    'xanchor': 'center',
                    'yanchor': 'top',
                    'font': dict(size=16, color='black', family="Arial")
                },
                yaxis_title="Значения",
                yaxis_title_font_color="black",
                yaxis_tickfont_color="black",
                xaxis_tickfont_color="black",
                height=500,
                margin=dict(l=50, r=20, t=80, b=50),
                showlegend=False,
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            # Добавляем линии статистики
            self._add_statistical_lines(fig, column, "vertical")
            
        else:
            # Горизонтальный Box Plot
            fig.add_trace(go.Box(
                x=self.df[column].dropna(),
                name=column,
                boxpoints=boxpoints,
                marker_color=box_color,
                line_color=line_color,
                fillcolor='rgba(70, 130, 180, 0.5)',
                orientation='h',
                whiskerwidth=0.2,
                jitter=0.3 if boxpoints == "all" else 0.5
            ))
            
            fig.update_layout(
                title={
                    'text': f"Box Plot: {column}",
                    'y': 0.95,
                    'x': 0.5,
                    'xanchor': 'center',
                    'yanchor': 'top',
                    'font': dict(size=16, color='black', family="Arial")
                },
                xaxis_title="Значения",
                xaxis_title_font_color="black",
                xaxis_tickfont_color="black",
                yaxis_tickfont_color="black",
                height=400,
                margin=dict(l=50, r=20, t=80, b=50),
                showlegend=False,
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            
            # Добавляем линии статистики
            self._add_statistical_lines(fig, column, "horizontal")
        
        # Отображаем диаграмму
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})
        
        # Детальная статистика
        if show_stats:
            with st.expander(f"📊 Детальная статистика для {column}", expanded=True):
                self._display_detailed_column_stats(column)
    
    def _add_statistical_lines(self, fig, column, orientation="vertical"):
        """Добавление статистических линий на график"""
        data = self.df[column].dropna()
        
        if len(data) == 0:
            return
        
        # Рассчитываем статистики
        q1 = data.quantile(0.25)
        median = data.median()
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        if orientation == "vertical":
            # Вертикальные линии (для горизонтального box plot)
            fig.add_vline(x=median, line_dash="dash", line_color='rgb(220, 20, 60)', 
                         opacity=0.7, annotation_text=f"Медиана: {median:.2f}")
            fig.add_vline(x=q1, line_dash="dot", line_color="green", 
                         opacity=0.5, annotation_text=f"Q1: {q1:.2f}")
            fig.add_vline(x=q3, line_dash="dot", line_color="green", 
                         opacity=0.5, annotation_text=f"Q3: {q3:.2f}")
            fig.add_vline(x=lower_bound, line_dash="dash", line_color="orange", 
                         opacity=0.3, annotation_text=f"Нижняя граница: {lower_bound:.2f}")
            fig.add_vline(x=upper_bound, line_dash="dash", line_color="orange", 
                         opacity=0.3, annotation_text=f"Верхняя граница: {upper_bound:.2f}")
        else:
            # Горизонтальные линии (для вертикального box plot)
            fig.add_hline(y=median, line_dash="dash", line_color='rgb(220, 20, 60)', 
                         opacity=0.7, annotation_text=f"Медиана: {median:.2f}")
            fig.add_hline(y=q1, line_dash="dot", line_color="green", 
                         opacity=0.5, annotation_text=f"Q1: {q1:.2f}")
            fig.add_hline(y=q3, line_dash="dot", line_color="green", 
                         opacity=0.5, annotation_text=f"Q3: {q3:.2f}")
            fig.add_hline(y=lower_bound, line_dash="dash", line_color="orange", 
                         opacity=0.3, annotation_text=f"Нижняя граница: {lower_bound:.2f}")
            fig.add_hline(y=upper_bound, line_dash="dash", line_color="orange", 
                         opacity=0.3, annotation_text=f"Верхняя граница: {upper_bound:.2f}")
    
    def _display_detailed_column_stats(self, column):
        """Отображение детальной статистики для столбца"""
        data = self.df[column].dropna()
        
        if len(data) == 0:
            st.warning("Нет данных для отображения")
            return
        
        # Рассчитываем все статистики
        stats = {
            'Основные статистики': {
                'Количество наблюдений': len(data),
                'Количество пропусков': self.df[column].isna().sum(),
                'Процент пропусков': f"{(self.df[column].isna().sum() / len(self.df) * 100):.2f}%",
                'Среднее': data.mean(),
                'Медиана': data.median(),
                'Стандартное отклонение': data.std(),
                'Минимум': data.min(),
                'Максимум': data.max(),
                'Размах': data.max() - data.min()
            },
            'Квартили': {
                'Q1 (25%)': data.quantile(0.25),
                'Q2 (50% - Медиана)': data.quantile(0.5),
                'Q3 (75%)': data.quantile(0.75),
                'IQR (Q3 - Q1)': data.quantile(0.75) - data.quantile(0.25)
            },
            'Границы выбросов (1.5 * IQR)': {
                'Нижняя граница (Q1 - 1.5*IQR)': data.quantile(0.25) - 1.5 * (data.quantile(0.75) - data.quantile(0.25)),
                'Верхняя граница (Q3 + 1.5*IQR)': data.quantile(0.75) + 1.5 * (data.quantile(0.75) - data.quantile(0.25))
            }
        }
        
        # Определяем выбросы
        q1 = stats['Квартили']['Q1 (25%)']
        q3 = stats['Квартили']['Q3 (75%)']
        iqr = stats['Квартили']['IQR (Q3 - Q1)']
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        n_outliers = len(outliers)
        perc_outliers = (n_outliers / len(data)) * 100
        
        stats['Выбросы'] = {
            'Количество выбросов': n_outliers,
            'Процент выбросов': f"{perc_outliers:.2f}%",
            'Минимальный выброс': outliers.min() if n_outliers > 0 else None,
            'Максимальный выброс': outliers.max() if n_outliers > 0 else None,
            'Среднее выбросов': outliers.mean() if n_outliers > 0 else None
        }
        
        # Форматирование и отображение статистики
        for category, values in stats.items():
            st.markdown(f"#### {category}")
            
            cols = st.columns(3)
            col_idx = 0
            
            for stat_name, stat_value in values.items():
                with cols[col_idx]:
                    if stat_value is None:
                        display_value = "—"
                    elif isinstance(stat_value, float):
                        display_value = f"{stat_value:.4f}"
                    elif isinstance(stat_value, (int, np.integer)):
                        display_value = f"{stat_value:,}"
                    else:
                        display_value = str(stat_value)
                    
                    st.metric(label=stat_name, value=display_value)
                
                col_idx = (col_idx + 1) % 3
            
            st.markdown("---")
        
        # Показываем значения выбросов (первые 20)
        if n_outliers > 0:
            with st.expander(f"Показать значения выбросов ({n_outliers} всего)"):
                if n_outliers > 20:
                    st.info(f"Показаны первые 20 из {n_outliers} выбросов")
                
                outliers_df = pd.DataFrame({
                    'Индекс': outliers.index,
                    'Значение': outliers.values
                }).sort_values('Значение', ascending=False).head(20)
                
                st.dataframe(outliers_df, hide_index=True)
    
    def _display_boxplots_grid(self, columns, orientation="Вертикальная", show_points=True):
        """Отображение сетки с Box Plot диаграммами (для режима 'Все столбцы')"""
        # Реализация остаётся такой же, как была
        # ... (ваш существующий код) ...
    
    def _display_outlier_statistics(self):
        """Отображение статистики по выбросам (остаётся без изменений)"""
        # ... (ваш существующий код) ...
    
    def _display_column_stats(self, col_name):
        """Отображение статистики для конкретного столбца (остаётся без изменений)"""
        # ... (ваш существующий код) ...