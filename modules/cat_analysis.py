"""Модуль анализа категориальных данных"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import random

class CatAnalysis:
    def __init__(self, df):
        self.df = df
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    def analyze_categorical_features(self):
        """Анализ категориальных признаков"""
        if not self.categorical_cols:
            st.info("В данных нет категориальных столбцов для анализа")
            return
            
        st.subheader("Анализ категориальных признаков")
        
        selected_cat_col = st.selectbox(
            "Выберите категориальный столбец для анализа:", 
            self.categorical_cols
        )

        cat_col = self._checkColumn(selected_cat_col)
        
        if selected_cat_col:
            col1, col2 = st.columns(2)
            
            with col1:
                self._plot_bar_chart(cat_col, selected_cat_col)
            
            with col2:
                self._plot_pie_chart(cat_col, selected_cat_col)
            
            col3, col4 = st.columns(2)
            
            with col3:
                self._plot_value_counts(cat_col, selected_cat_col)
            
            with col4:
                self._plot_histogram_for_categorical(cat_col, selected_cat_col)
            
            self._display_categorical_stats(cat_col)
    
    def _plot_bar_chart(self, column, column_name):
        """Построение столбчатой диаграммы (bar chart)"""
        value_counts = column.value_counts().head(15)
        
        fig = px.bar(
            x=value_counts.index,
            y=value_counts.values,
            title=f'Топ-15 значений в столбце "{column_name}"',
            labels={'x': column_name, 'y': 'Количество'},
            color=value_counts.values,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_pie_chart(self, column, column_name):
        """Построение круговой диаграммы"""
        # Берем топ-10 значений, остальное объединяем в "Другие"
        value_counts = column.value_counts()
        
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
            title=f'Распределение значений в "{column_name}"',
            hole=0.3  # Кольцевая диаграмма
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_value_counts(self, column, column_name):
        """Построение графика количества значений"""
        value_counts = column.value_counts()
        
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
            title=f'Количество каждого значения в "{column_name}"',
            xaxis_title='Значения',
            yaxis_title='Количество',
            height=350,
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _plot_histogram_for_categorical(self, column, column_name):
        """Гистограмма для категориальных данных (правильный вариант)"""
        # Для категориальных данных используем bar chart с частотой
        value_counts = column.value_counts().head(20)
        
        # Создаем гистограмму (но это фактически bar chart)
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=column,
            nbinsx=min(20, len(value_counts)),  # Ограничиваем количество бинов
            name=column_name,
            marker_color='lightblue',
            opacity=0.7
        ))
        
        fig.update_layout(
            title=f'Распределение значений в "{column_name}"',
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
        st.write("**Статистика по категориальному признаку:**")
        
        # Получаем значения
        unique_count = column.nunique()
        
        mode_result = column.mode()
        most_frequent = mode_result[0] if len(mode_result) > 0 else 'N/A'
        
        value_counts = column.value_counts()
        freq_most_frequent = value_counts.iloc[0] if len(value_counts) > 0 else 0
        
        # Вычисляем дополнительные статистики
        total_count = len(column.dropna())
        missing_count = column.isnull().sum()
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
        
        value_counts = column.value_counts(normalize=True)
        entropy = -np.sum(value_counts * np.log2(value_counts + 1e-10))  # +1e-10 для избежания log(0)
        
        return entropy
    
    """Модуль анализа категориальных данных"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import numpy as np
import random

class CategoricalAnalysisTest:
    def __init__(self, df):
        self.df = df
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    def analyze_categorical_features(self):
        """Анализ категориальных признаков"""
        if not self.categorical_cols:
            st.info("В данных нет категориальных столбцов для анализа")
            return
            
        st.subheader("Анализ категориальных признаков")
        
        selected_cat_col = st.selectbox(
            "Выберите категориальный столбец для анализа:", 
            self.categorical_cols
        )

        cat_col = self._checkColumn(selected_cat_col)
        
        # Проверяем, что cat_col не None и содержит данные
        if selected_cat_col and cat_col is not None and len(cat_col) > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                self._plot_bar_chart(cat_col, selected_cat_col)
            
            with col2:
                self._plot_pie_chart(cat_col, selected_cat_col)
            
            col3, col4 = st.columns(2)
            
            with col3:
                self._plot_value_counts(cat_col, selected_cat_col)
            
            with col4:
                self._plot_histogram_for_categorical(cat_col, selected_cat_col)
            
            self._display_categorical_stats(cat_col, selected_cat_col)
        elif selected_cat_col and cat_col is not None and len(cat_col) == 0:
            st.warning(f"Столбец '{selected_cat_col}' пуст (не содержит данных)")
        elif selected_cat_col:
            st.warning(f"Не удалось обработать столбец '{selected_cat_col}'")
    
    def _plot_bar_chart(self, column, column_name):
        """Построение столбчатой диаграммы (bar chart)"""
        # Проверяем, что column не None
        if column is None:
            st.warning("Нет данных для построения графика")
            return
            
        try:
            value_counts = column.value_counts().head(15)
            
            if len(value_counts) == 0:
                st.warning("Нет уникальных значений для построения графика")
                return
                
            fig = px.bar(
                x=value_counts.index,
                y=value_counts.values,
                title=f'Топ-15 значений в столбце "{column_name}"',
                labels={'x': column_name, 'y': 'Количество'},
                color=value_counts.values,
                color_continuous_scale='viridis'
            )
            
            fig.update_layout(
                xaxis_tickangle=-45,
                height=400,
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка при построении столбчатой диаграммы: {str(e)}")
    
    def _plot_pie_chart(self, column, column_name):
        """Построение круговой диаграммы"""
        # Проверяем, что column не None
        if column is None:
            st.warning("Нет данных для построения графика")
            return
            
        try:
            # Берем топ-10 значений, остальное объединяем в "Другие"
            value_counts = column.value_counts()
            
            if len(value_counts) == 0:
                st.warning("Нет уникальных значений для построения графика")
                return
            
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
                title=f'Распределение значений в "{column_name}"',
                hole=0.3  # Кольцевая диаграмма
            )
            
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка при построении круговой диаграммы: {str(e)}")
    
    def _plot_value_counts(self, column, column_name):
        """Построение графика количества значений"""
        # Проверяем, что column не None
        if column is None:
            st.warning("Нет данных для построения графика")
            return
            
        try:
            value_counts = column.value_counts()
            
            if len(value_counts) == 0:
                st.warning("Нет уникальных значений для построения графика")
                return
            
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
                title=f'Количество каждого значения в "{column_name}"',
                xaxis_title='Значения',
                yaxis_title='Количество',
                height=350,
                xaxis_tickangle=-45
            )
            
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка при построении графика значений: {str(e)}")
    
    def _plot_histogram_for_categorical(self, column, column_name):
        """Гистограмма для категориальных данных (правильный вариант)"""
        # Проверяем, что column не None
        if column is None:
            st.warning("Нет данных для построения графика")
            return
            
        try:
            # Для категориальных данных используем bar chart с частотой
            value_counts = column.value_counts().head(20)
            
            if len(value_counts) == 0:
                st.warning("Нет уникальных значений для построения графика")
                return
            
            # Создаем гистограмму (но это фактически bar chart)
            fig = go.Figure()
            
            fig.add_trace(go.Histogram(
                x=column,
                nbinsx=min(20, len(value_counts)),  # Ограничиваем количество бинов
                name=column_name,
                marker_color='lightblue',
                opacity=0.7
            ))
            
            fig.update_layout(
                title=f'Распределение значений в "{column_name}"',
                xaxis_title=column_name,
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
        except Exception as e:
            st.error(f"Ошибка при построении гистограммы: {str(e)}")
    
    def _display_categorical_stats(self, column, column_name):
        """Отображение статистики по категориальному признаку"""
        # Проверяем, что column не None
        if column is None:
            st.warning("Нет данных для отображения статистики")
            return
            
        try:
            st.write(f"**📋 Статистика по категориальному признаку '{column_name}':**")
            
            # Получаем значения
            unique_count = column.nunique()
            
            mode_result = column.mode()
            most_frequent = mode_result[0] if len(mode_result) > 0 else 'N/A'
            
            value_counts = column.value_counts()
            freq_most_frequent = value_counts.iloc[0] if len(value_counts) > 0 else 0
            
            # Вычисляем дополнительные статистики
            total_count = len(column.dropna())
            missing_count = column.isnull().sum()
            missing_percentage = (missing_count / len(column)) * 100 if len(column) > 0 else 0
            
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
                    str(int(unique_count)),
                    str(most_frequent),
                    str(int(freq_most_frequent)),
                    str(int(missing_count)),
                    f"{missing_percentage:.2f}%",
                    f"{entropy:.3f}",
                    f"{cardinality_ratio:.3f}"
                ]
            }
            
            cat_stats = pd.DataFrame(stats_data)
            st.dataframe(cat_stats, width='stretch')
        except Exception as e:
            st.error(f"Ошибка при отображении статистики: {str(e)}")
    
    def _calculate_entropy(self, column):
        """Расчет энтропии для категориального признака"""
        if column is None:
            return 0.0
            
        try:
            value_counts = column.value_counts(normalize=True)
            if len(value_counts) == 0:
                return 0.0
            entropy = -np.sum(value_counts * np.log2(value_counts + 1e-10))
            return entropy
        except:
            return 0.0
    
    def _checkColumn(self, column_name):
        """Обработка столбца с возможными списками значений"""
        # Базовые проверки
        if column_name not in self.df.columns:
            return None
        if len(self.df) == 0:
            return None
            
        column_data = self.df[column_name]
        
        # Если все значения NaN
        if column_data.isna().all():
            return column_data
        
        # Проверяем все не-NaN значения
        non_null_values = column_data.dropna()
        
        # Счетчики для разных форматов
        list_count = 0
        str_with_brackets_count = 0
        str_with_comma_count = 0
        str_with_spaces_count = 0
        simple_str_count = 0
        other_count = 0
        
        # Анализируем первые N значений (или все)
        sample_size = min(100, len(non_null_values))  # Проверяем до 100 значений
        sample_values = non_null_values.head(sample_size)
        
        for value in sample_values:
            # Тип 1: Python список
            if isinstance(value, list):
                list_count += 1
            # Тип 2: Строка
            elif isinstance(value, str):
                str_value = str(value).strip()
                
                if str_value.startswith('[') and str_value.endswith(']'):
                    str_with_brackets_count += 1
                elif ',' in str_value:
                    str_with_comma_count += 1
                elif ' ' in str_value and len(str_value.split()) > 1:
                    str_with_spaces_count += 1
                else:
                    simple_str_count += 1
            else:
                other_count += 1
        
        # Определяем преобладающий формат
        format_counts = {
            'list': list_count,
            'str_list': str_with_brackets_count,
            'comma_separated': str_with_comma_count,
            'space_separated': str_with_spaces_count,
            'simple': simple_str_count,
            'other': other_count
        }
        
        # Исправленная строка: используем format_counts.get как функцию для key
        dominant_format = max(format_counts, key=format_counts.get)
        total_checked = sum(format_counts.values())
        
        # Если большинство значений - простые строки, возвращаем как есть
        if dominant_format == 'simple' or total_checked == 0:
            return column_data
        
        # Обрабатываем в зависимости от формата
        if dominant_format == 'list':
            return self._createItemsFromLists(column_name)
        elif dominant_format == 'str_list':
            return self._createItemsFromStrAsList(column_name)
        elif dominant_format == 'comma_separated':
            return self._createItemsFromStrWithComma(column_name)
        elif dominant_format == 'space_separated':
            return self._createItemsFromStrWithSpaces(column_name)
        else:
            return column_data

    def _createItemsFromLists(self, column_name):
        """Извлечение элементов из списков"""
        all_items = []
        
        for value in self.df[column_name].dropna():
            if isinstance(value, list):
                all_items.extend([str(item) for item in value])
        
        return pd.Series(all_items) if all_items else pd.Series(dtype='object')
    
    def _createItemsFromStrAsList(self, column_name):
        """Обработка строк в формате Python-списка"""
        all_items = []
        
        for value in self.df[column_name].dropna():
            str_value = str(value).strip()
            if str_value.startswith('[') and str_value.endswith(']'):
                without_brackets = str_value[1:-1]
                parts = [p.strip().strip("'\"") for p in without_brackets.split(',') if p.strip()]
                all_items.extend(parts)
        
        return pd.Series(all_items) if all_items else pd.Series(dtype='object')
    
    def _createItemsFromStrWithComma(self, column_name):
        """Обработка строк с разделителем-запятой"""
        all_items = []
        
        for value in self.df[column_name].dropna():
            str_value = str(value).strip()
            parts = [p.strip() for p in str_value.split(',') if p.strip()]
            all_items.extend(parts)
        
        return pd.Series(all_items) if all_items else pd.Series(dtype='object')
    
    def _createItemsFromStrWithSpaces(self, column_name):
        """Обработка строк с разделителем-пробелом"""
        all_items = []
        
        for value in self.df[column_name].dropna():
            str_value = str(value).strip()
            parts = [p.strip() for p in str_value.split() if p.strip()]
            all_items.extend(parts)
        
        return pd.Series(all_items) if all_items else pd.Series(dtype='object')
    
    """
    def _checkColumn(self, column):

        random_idx = random.randint(0, len(self.df[column].dropna()) - 1)
        value_to_check = self.df[column].dropna().iloc[random_idx]

        if isinstance(value_to_check, list):
            return self._createItemsFromLists(column)

        # 2. Проверка, является ли строкой, которая выглядит как список
        elif isinstance(value_to_check, str):
            str_value = str(value_to_check).strip()
            
            # Проверка на формат Python-списка в строке
            if str_value.startswith('[') and str_value.endswith(']'):
                return self._createItemsFromStrAsList(column)
            
            # Проверка на перечисление через запятую
            elif ',' in str_value:
                return self._createItemsFromStrWithComma(column)
            
            # Проверка на перечисление через пробел
            elif ' ' in str_value:
                #return self._createItemsFromStrWithSpaces(column)
                return self.df[column]
            
        else:
            return self.df[column]

    def _createItemsFromLists(self, column):

        all_items = []

        for value in self.df[column].dropna():
            all_items.extend(value)

        return pd.Series(all_items)
    
    def _createItemsFromStrAsList(self, column):

        all_items = []

        for value in self.df[column].dropna():
            without_brackets = value[1:-1]
            parts = [p.strip() for p in without_brackets.split(',')]
            all_items.extend(parts)

        return pd.Series(all_items)
    
    def _createItemsFromStrWithComma(self, column):

        all_items = []

        for value in self.df[column].dropna():
            parts = [p.strip() for p in value.split(',')]
            all_items.extend(parts)

        return pd.Series(all_items)
    
    def _createItemsFromStrWithSpaces(self, column):

        all_items = []

        for value in self.df[column].dropna():
            parts = [p.strip() for p in value.split()]
            all_items.extend(parts)

        return pd.Series(all_items)
    """