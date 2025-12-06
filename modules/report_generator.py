"""Модуль генерации отчетов"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime

class ReportGenerator:
    def __init__(self, df):
        self.df = df
        self.report_html = ""
    
    def generate_report(self):
        """Генерация полного HTML отчета"""
        html_parts = []
        
        # Заголовок отчета
        html_parts.append(self._generate_header())
        
        # Базовая информация
        html_parts.append(self._generate_basic_info())
        
        # Анализ пропусков
        html_parts.append(self._generate_missing_analysis())
        
        # Анализ числовых данных
        html_parts.append(self._generate_numeric_analysis())
        
        # Анализ категориальных данных
        html_parts.append(self._generate_categorical_analysis())
        
        # Анализ корреляций
        html_parts.append(self._generate_correlation_analysis())
        
        # Анализ выбросов
        html_parts.append(self._generate_outlier_analysis())
        
        full_report = "\n".join(html_parts)
        
        # Добавляем CSS стили
        styled_report = self._add_css_styles(full_report)
        
        return styled_report
    
    def _generate_header(self):
        """Генерация заголовка отчета"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Report</title>
        </head>
        <body>
            <div class="report-header">
                <h1>Отчет разведочного анализа данных</h1>
                <p><strong>Размер датасета:</strong> {self.df.shape[0]} строк × {self.df.shape[1]} столбцов</p>
            </div>
            <hr>
        """
    
    def _generate_basic_info(self):
        """Генерация базовой информации"""
        basic_info = f"""
        <div class="section">
            <h2>Базовая информация</h2>
            
            <div class="metrics">
                <div class="metric-card">
                    <h3>Количество строк</h3>
                    <p class="metric-value">{self.df.shape[0]}</p>
                </div>
                <div class="metric-card">
                    <h3>Количество столбцов</h3>
                    <p class="metric-value">{self.df.shape[1]}</p>
                </div>
                <div class="metric-card">
                    <h3>Пропущенные значения</h3>
                    <p class="metric-value">{self.df.isnull().sum().sum()}</p>
                </div>
            </div>
            
            <h3>Типы данных:</h3>
            {self._generate_dtype_table()}
            
            <h3>Первые 5 строк:</h3>
            {self.df.head().to_html(classes='dataframe')}
        </div>
        <hr>
        """
        return basic_info
    
    def _generate_dtype_table(self):
        """Генерация таблицы типов данных"""
        dtype_counts = self.df.dtypes.value_counts()
        dtype_df = pd.DataFrame({
            'Тип данных': [str(dt) for dt in dtype_counts.index],
            'Количество': dtype_counts.values
        })
        return dtype_df.to_html(index=False, classes='dataframe')
    
    def _generate_missing_analysis(self):
        """Генерация анализа пропусков"""
        missing_stats = self.df.isnull().sum()
        missing_stats = missing_stats[missing_stats > 0]
        
        if len(missing_stats) == 0:
            missing_html = "<p class='success'>Нет пропущенных значений в данных</p>"
        else:
            missing_df = pd.DataFrame({
                'Столбец': missing_stats.index,
                'Пропуски': missing_stats.values,
                'Доля (%)': (missing_stats.values / len(self.df) * 100).round(2)
            })
            missing_html = missing_df.to_html(index=False, classes='dataframe')
            
            # Добавляем предупреждения
            high_missing = missing_df[missing_df['Доля (%)'] > 50]
            if not high_missing.empty:
                missing_html += f"""
                <div class="warning">
                    Столбцы {', '.join(high_missing['Столбец'].tolist())} 
                    содержат более 50% пропусков!
                </div>
                """
        
        return f"""
        <div class="section">
            <h2>Анализ пропущенных значений</h2>
            {missing_html}
        </div>
        <hr>
        """
    
    def _generate_numeric_analysis(self):
        """Генерация анализа числовых данных"""
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        
        if not numeric_cols:
            return "<div class='section'><h2>Числовые данные</h2><p>Нет числовых столбцов</p></div><hr>"
        
        # Описательная статистика
        desc_stats = self.df[numeric_cols].describe().T.round(3)
        stats_html = desc_stats.to_html(classes='dataframe')
        
        # Распределение данных
        distribution_info = ""
        for col in numeric_cols[:5]:  # Ограничимся 5 столбцами
            skewness = self.df[col].skew()
            kurtosis = self.df[col].kurtosis()
            
            skew_type = "симметричное" if abs(skewness) < 0.5 else \
                       "правостороннее" if skewness > 0 else "левостороннее"
            
            kurtosis_type = "нормальное" if abs(kurtosis) < 1 else \
                           "островершинное" if kurtosis > 0 else "плосковершинное"
            
            distribution_info += f"""
            <tr>
                <td>{col}</td>
                <td>{skewness:.3f}</td>
                <td>{skew_type}</td>
                <td>{kurtosis:.3f}</td>
                <td>{kurtosis_type}</td>
            </tr>
            """
        
        distribution_table = f"""
        <h3>Распределение числовых признаков:</h3>
        <table class='dataframe'>
            <thead>
                <tr>
                    <th>Столбец</th>
                    <th>Асимметрия</th>
                    <th>Тип</th>
                    <th>Эксцесс</th>
                    <th>Тип</th>
                </tr>
            </thead>
            <tbody>
                {distribution_info}
            </tbody>
        </table>
        """
        
        return f"""
        <div class="section">
            <h2>Анализ числовых данных</h2>
            <p><strong>Количество числовых признаков:</strong> {len(numeric_cols)}</p>
            
            <h3>Описательная статистика:</h3>
            {stats_html}
            
            {distribution_table if distribution_info else ""}
        </div>
        <hr>
        """
    
    def _generate_categorical_analysis(self):
        """Генерация анализа категориальных данных"""
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if not categorical_cols:
            return "<div class='section'><h2>Категориальные данные</h2><p>Нет категориальных столбцов</p></div><hr>"
        
        cat_info = ""
        for col in categorical_cols:
            unique_count = self.df[col].nunique()

            cat_col = self._checkColumn(col)
            most_common = cat_col.mode()[0] if len(cat_col.mode()) > 0 else "N/A"
            
            cat_info += f"""
            <tr>
                <td>{col}</td>
                <td>{unique_count}</td>
                <td>{most_common}</td>
            </tr>
            """
        
        cat_table = f"""
        <h3>Категориальные признаки:</h3>
        <table class='dataframe'>
            <thead>
                <tr>
                    <th>Столбец</th>
                    <th>Уникальных значений</th>
                    <th>Самое частое</th>
                </tr>
            </thead>
            <tbody>
                {cat_info}
            </tbody>
        </table>
        """
        
        return f"""
        <div class="section">
            <h2>Анализ категориальных данных</h2>
            <p><strong>Количество категориальных признаков:</strong> {len(categorical_cols)}</p>
            {cat_table}
        </div>
        <hr>
        """
    
    def _generate_correlation_analysis(self):
        """Генерация анализа корреляций"""
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        
        if len(numeric_cols) < 2:
            return "<div class='section'><h2>Анализ корреляций</h2><p>Недостаточно числовых столбцов для анализа корреляций</p></div><hr>"
        
        # Матрица корреляций
        corr_matrix = self.df[numeric_cols].corr()
        
        # Находим сильные корреляции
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
        
        corr_html = ""
        if strong_correlations:
            for corr in strong_correlations[:10]:  # Ограничимся 10 корреляциями
                corr_type = "положительная" if corr['Корреляция'] > 0 else "отрицательная"
                corr_html += f"""
                <div class="insight">
                    <strong>{corr_type.capitalize()} корреляция:</strong> 
                    {corr['Признак 1']} и {corr['Признак 2']} (r = {corr['Корреляция']})
                </div>
                """
        
        return f"""
        <div class="section">
            <h2>Анализ корреляций</h2>
            <p><strong>Сильные корреляции (|r| > 0.7):</strong></p>
            {corr_html if corr_html else "<p>Нет сильных корреляций</p>"}
        </div>
        <hr>
        """
    
    def _generate_outlier_analysis(self):
        """Генерация анализа выбросов с вертикальными Box Plot диаграммами"""
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        
        if not numeric_cols:
            return "<div class='section'><h2>Анализ выбросов</h2><p>Нет числовых столбцов для анализа выбросов</p></div><hr>"
        
        outlier_info = ""
        boxplot_html = ""
        
        for col in numeric_cols[:10]:  # Ограничимся 10 столбцами для производительности
            # Рассчитываем статистику для выбросов
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            n_outliers = outliers.shape[0]
            perc_outliers = (n_outliers / len(self.df)) * 100 if len(self.df) > 0 else 0
            
            # Добавляем строку в таблицу
            if n_outliers > 0:
                outlier_info += f"""
                <tr>
                    <td>{col}</td>
                    <td>{n_outliers}</td>
                    <td>{perc_outliers:.1f}%</td>
                    <td>{self.df[col].median():.2f}</td>
                    <td>{iqr:.2f}</td>
                </tr>
                """
            
            # Создаем вертикальный Box Plot для каждого столбца
            boxplot_html += self._generate_vertical_boxplot_html(col, q1, q3, iqr, n_outliers)
        
        # Таблица выбросов
        if outlier_info:
            outlier_table = f"""
            <h3>Столбцы с выбросами:</h3>
            <table class='dataframe'>
                <thead>
                    <tr>
                        <th>Столбец</th>
                        <th>Выбросы</th>
                        <th>Доля (%)</th>
                        <th>Медиана</th>
                        <th>IQR</th>
                    </tr>
                </thead>
                <tbody>
                    {outlier_info}
                </tbody>
            </table>
            """
        else:
            outlier_table = "<p>Выбросы не обнаружены</p>"
        
        return f"""
        <div class="section">
            <h2>Анализ выбросов</h2>
            {outlier_table}
            <br>
            <h3>Box Plot диаграммы (вертикальные):</h3>
            <div class="boxplot-container" style="display: flex; flex-wrap: wrap; gap: 30px; justify-content: center;">
                {boxplot_html}
            </div>
        </div>
        <hr>
        """

    def _generate_vertical_boxplot_html(self, column_name, q1, q3, iqr, n_outliers):
        """Генерация HTML для вертикальной Box Plot диаграммы"""
        # Подготавливаем данные
        data = self.df[column_name].dropna()
        median = data.median()
        lower_whisker = max(data.min(), q1 - 1.5 * iqr)
        upper_whisker = min(data.max(), q3 + 1.5 * iqr)
        
        # Находим выбросы
        outliers = data[(data < lower_whisker) | (data > upper_whisker)]
        
        # Параметры SVG
        plot_width = 250  # Ширина для вертикального боксплота
        plot_height = 350  # Высота увеличена для вертикального отображения
        box_width = 40
        padding = 50
        
        # Масштабируем значения для вертикальной оси Y
        data_min = data.min()
        data_max = data.max()
        data_range = data_max - data_min if data_max != data_min else 1
        
        def scale_value(value):
            # Для вертикального: значение -> координата Y
            return plot_height - padding - ((value - data_min) / data_range) * (plot_height - 2 * padding)
        
        # Координаты для вертикального боксплота
        q1_scaled = scale_value(q1)
        median_scaled = scale_value(median)
        q3_scaled = scale_value(q3)
        lower_whisker_scaled = scale_value(lower_whisker)
        upper_whisker_scaled = scale_value(upper_whisker)
        
        # Центральная линия для бокса
        center_x = plot_width / 2
        
        # Создаем SVG
        svg = f"""
        <div class="boxplot-item" style="width: {plot_width}px; margin: 10px;">
            <h4 style="text-align: center; margin-bottom: 15px; font-size: 14px;">{column_name}</h4>
            <div style="text-align: center; font-size: 12px; color: #666; margin-bottom: 5px;">
                Выбросов: <span style="color: {'red' if n_outliers > 0 else 'green'}">{n_outliers}</span>
            </div>
            
            <svg width="{plot_width}" height="{plot_height}" style="background-color: #f8f9fa; border-radius: 8px; border: 1px solid #ddd;">
                <!-- Ось Y (вертикальная) -->
                <line x1="{padding}" y1="{padding}" x2="{padding}" y2="{plot_height - padding}" 
                    stroke="black" stroke-width="1"/>
                
                <!-- Нижний ус (горизонтальная линия) -->
                <line x1="{center_x - box_width/2}" y1="{lower_whisker_scaled}" 
                    x2="{center_x + box_width/2}" y2="{lower_whisker_scaled}" 
                    stroke="black" stroke-width="1.5"/>
                
                <!-- Верхний ус (горизонтальная линия) -->
                <line x1="{center_x - box_width/2}" y1="{upper_whisker_scaled}" 
                    x2="{center_x + box_width/2}" y2="{upper_whisker_scaled}" 
                    stroke="black" stroke-width="1.5"/>
                
                <!-- Вертикальная линия между усами -->
                <line x1="{center_x}" y1="{lower_whisker_scaled}" 
                    x2="{center_x}" y2="{upper_whisker_scaled}" 
                    stroke="black" stroke-width="1" stroke-dasharray="2,2"/>
                
                <!-- Ящик (Box) - вертикальный прямоугольник -->
                <rect x="{center_x - box_width/2}" y="{q3_scaled}" 
                    width="{box_width}" height="{q1_scaled - q3_scaled}" 
                    fill="rgba(70, 130, 180, 0.6)" stroke="rgb(30, 60, 120)" stroke-width="1.5"/>
                
                <!-- Медиана (горизонтальная линия) -->
                <line x1="{center_x - box_width/2}" y1="{median_scaled}" 
                    x2="{center_x + box_width/2}" y2="{median_scaled}" 
                    stroke="rgb(220, 20, 60)" stroke-width="3"/>
                
                <!-- Выбросы -->
                {self._generate_outlier_points_vertical(outliers, center_x, scale_value, plot_width)}
                
                <!-- Подписи на оси Y -->
                <text x="{padding - 10}" y="{lower_whisker_scaled}" text-anchor="end" font-size="10" dy="0.3em">
                    {lower_whisker:.1f}
                </text>
                <text x="{padding - 10}" y="{q1_scaled}" text-anchor="end" font-size="10" dy="0.3em">
                    Q1={q1:.1f}
                </text>
                <text x="{center_x + box_width/2 + 5}" y="{median_scaled}" text-anchor="start" font-size="10" fill="rgb(220, 20, 60)" dy="0.3em">
                    Med={median:.1f}
                </text>
                <text x="{padding - 10}" y="{q3_scaled}" text-anchor="end" font-size="10" dy="0.3em">
                    Q3={q3:.1f}
                </text>
                <text x="{padding - 10}" y="{upper_whisker_scaled}" text-anchor="end" font-size="10" dy="0.3em">
                    {upper_whisker:.1f}
                </text>
            </svg>
            
            <!-- Статистика -->
            <div class="boxplot-stats" style="margin-top: 10px; font-size: 11px;">
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 2px;"><strong>Медиана:</strong></td>
                        <td style="padding: 2px;">{median:.2f}</td>
                        <td style="padding: 2px;"><strong>IQR:</strong></td>
                        <td style="padding: 2px;">{iqr:.2f}</td>
                    </tr>
                    <tr>
                        <td style="padding: 2px;"><strong>Min:</strong></td>
                        <td style="padding: 2px;">{data.min():.2f}</td>
                        <td style="padding: 2px;"><strong>Max:</strong></td>
                        <td style="padding: 2px;">{data.max():.2f}</td>
                    </tr>
                </table>
            </div>
        </div>
        """
        
        return svg

    def _generate_outlier_points_vertical(self, outliers, center_x, scale_func, plot_width):
        """Генерация SVG точек для выбросов в вертикальном боксплоте"""
        if len(outliers) == 0:
            return ""
        
        points_svg = ""
        # Ограничим количество отображаемых точек
        display_outliers = outliers.head(15) if len(outliers) > 15 else outliers
        
        for outlier in display_outliers:
            y = scale_func(outlier)
            # Разбрасываем точки по горизонтали для лучшей визуализации
            x_offset = center_x + np.random.uniform(-15, 15)
            points_svg += f'<circle cx="{x_offset}" cy="{y}" r="3" fill="red" opacity="0.7"/>\n'
        
        if len(outliers) > 15:
            points_svg += f'<text x="{plot_width - 40}" y="20" font-size="9" fill="red">+{len(outliers) - 15}</text>\n'
        
        return points_svg

    """
    def _generate_outlier_analysis(self):
        Генерация анализа выбросов
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        
        if not numeric_cols:
            return "<div class='section'><h2>Анализ выбросов</h2><p>Нет числовых столбцов для анализа выбросов</p></div><hr>"
        
        outlier_info = ""
        for col in numeric_cols:  # Ограничимся 10 столбцами
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            n_outliers = outliers.shape[0]
            perc_outliers = (n_outliers / len(self.df)) * 100 if len(self.df) > 0 else 0
            
            if n_outliers > 0:
                outlier_info += f
                <tr>
                    <td>{col}</td>
                    <td>{n_outliers}</td>
                    <td>{perc_outliers:.1f}%</td>
                </tr>
                
        
        if outlier_info:
            outlier_table = f
            <h3>Столбцы с выбросами:</h3>
            <table class='dataframe'>
                <thead>
                    <tr>
                        <th>Столбец</th>
                        <th>Количество выбросов</th>
                        <th>Доля (%)</th>
                    </tr>
                </thead>
                <tbody>
                    {outlier_info}
                </tbody>
            </table>
            
        else:
            outlier_table = "<p>Выбросы не обнаружены</p>"
        
        return f
        <div class="section">
            <h2>Анализ выбросов</h2>
            {outlier_table}
        </div>
        <hr>
    """
    
    def _generate_insights(self):
        """Генерация инсайтов и рекомендаций"""
        insights = []
        
        # 1. Пропуски
        missing_total = self.df.isnull().sum().sum()
        if missing_total > 0:
            missing_percentage = (missing_total / (self.df.shape[0] * self.df.shape[1])) * 100
            if missing_percentage > 10:
                insights.append("<strong>Высокий уровень пропусков</strong> - рекомендуется провести тщательную обработку пропущенных значений")
        
        # 2. Дубликаты
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            insights.append("<strong>Обнаружены дубликаты</strong> - рекомендуется удалить дублирующиеся строки")
        
        # 3. Типы данных
        object_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        if object_cols:
            insights.append(f"<strong>{len(object_cols)} текстовых столбцов</strong> - рассмотрите возможность кодирования для анализа")
        
        # 4. Числовые признаки
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        if numeric_cols:
            insights.append(f"<strong>{len(numeric_cols)} числовых признаков</strong> - готовы для статистического анализа")
        
        # 5. Рекомендации по обработке
        insights.append("<strong>Рекомендации:</strong> Используйте вкладку 'Обработка данных' для очистки и подготовки данных")
        
        insights_html = "".join([f"<div class='insight'>{insight}</div>" for insight in insights])
        
        return f"""
        <div class="section">
            <h2>Ключевые инсайты и рекомендации</h2>
            {insights_html}
        </div>
        """
    
    def _add_css_styles(self, html_content):
        """Добавление CSS стилей к отчету"""
        css_styles = """
        <style>
            body {
                font-family: 'Arial', sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f8f9fa;
            }
            
            .report-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                border-radius: 10px;
                margin-bottom: 30px;
                text-align: center;
            }
            
            .report-header h1 {
                margin: 0;
                font-size: 2.5em;
            }
            
            .section {
                background: white;
                padding: 25px;
                margin: 20px 0;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            
            .section h2 {
                color: #2c3e50;
                border-bottom: 3px solid #3498db;
                padding-bottom: 10px;
                margin-top: 0;
            }
            
            .metrics {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin: 20px 0;
            }
            
            .metric-card {
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
            }
            
            .metric-value {
                font-size: 2.5em;
                font-weight: bold;
                margin: 10px 0;
            }
            
            .dataframe {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
            }
            
            .dataframe th {
                background-color: #3498db;
                color: white;
                padding: 12px;
                text-align: left;
            }
            
            .dataframe td {
                padding: 10px;
                border-bottom: 1px solid #ddd;
            }
            
            .dataframe tr:nth-child(even) {
                background-color: #f8f9fa;
            }
            
            .dataframe tr:hover {
                background-color: #e8f4fc;
            }
            
            .insight {
                background: #e8f4fc;
                border-left: 4px solid #3498db;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            }
            
            .warning {
                background: #fff3cd;
                border-left: 4px solid #ffc107;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
                color: #856404;
            }
            
            .success {
                background: #d4edda;
                border-left: 4px solid #28a745;
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
                color: #155724;
            }
            
            hr {
                border: none;
                height: 2px;
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                margin: 40px 0;
            }

            .boxplot-container {
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                margin-top: 20px;
            }

            .boxplot-item {
                background: white;
                padding: 15px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                width: 48%;
                min-width: 300px;
            }

            .boxplot-stats table {
                width: 100%;
                border-collapse: collapse;
                font-size: 12px;
                margin-top: 10px;
            }

            .boxplot-stats td {
                padding: 2px 5px;
                border: none;
            }

            .boxplot-stats tr:nth-child(even) {
                background-color: #f8f9fa;
            }

            @media (max-width: 768px) {
                .boxplot-item {
                    width: 100%;
                }
            }
        </style>
        """
        
        # Заменяем </head> на стили + </head>
        if '</head>' in html_content:
            html_content = html_content.replace('</head>', css_styles + '</head>')
        else:
            # Если нет </head>, добавляем стили в начало body
            html_content = html_content.replace('<body>', '<body>' + css_styles)
        
        return html_content + '</body></html>'
    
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
                #elif ' ' in str_value and len(str_value.split()) > 1:
                #    str_with_spaces_count += 1
                #else:
                #    simple_str_count += 1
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
        #elif dominant_format == 'space_separated':
            #return self._createItemsFromStrWithSpaces(column_name)
            #return column_data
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