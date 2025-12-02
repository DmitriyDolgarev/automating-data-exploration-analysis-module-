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
            <title>AutoEDA Report</title>
        </head>
        <body>
            <div class="report-header">
                <h1>AutoEDA - Отчет разведочного анализа данных</h1>
                <p><strong>Дата генерации:</strong> {timestamp}</p>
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
                <div class="metric-card">
                    <h3>Дубликаты</h3>
                    <p class="metric-value">{self.df.duplicated().sum()}</p>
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
                    <strong>ВНИМАНИЕ:</strong> Столбцы {', '.join(high_missing['Столбец'].tolist())} 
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
        for col in categorical_cols[:5]:  # Ограничимся 5 столбцами
            unique_count = self.df[col].nunique()
            most_common = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else "N/A"
            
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
        """Генерация анализа выбросов"""
        numeric_cols = self.df.select_dtypes(include=['number']).columns.tolist()
        
        if not numeric_cols:
            return "<div class='section'><h2>Анализ выбросов</h2><p>Нет числовых столбцов для анализа выбросов</p></div><hr>"
        
        outlier_info = ""
        for col in numeric_cols[:10]:  # Ограничимся 10 столбцами
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            n_outliers = outliers.shape[0]
            perc_outliers = (n_outliers / len(self.df)) * 100 if len(self.df) > 0 else 0
            
            if n_outliers > 0:
                outlier_info += f"""
                <tr>
                    <td>{col}</td>
                    <td>{n_outliers}</td>
                    <td>{perc_outliers:.1f}%</td>
                </tr>
                """
        
        if outlier_info:
            outlier_table = f"""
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
            """
        else:
            outlier_table = "<p>Выбросы не обнаружены</p>"
        
        return f"""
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
        </style>
        """
        
        # Заменяем </head> на стили + </head>
        if '</head>' in html_content:
            html_content = html_content.replace('</head>', css_styles + '</head>')
        else:
            # Если нет </head>, добавляем стили в начало body
            html_content = html_content.replace('<body>', '<body>' + css_styles)
        
        return html_content + '</body></html>'