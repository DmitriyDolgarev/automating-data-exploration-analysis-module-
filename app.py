"""Главный файл приложения AutoEDA"""
import streamlit as st
import pandas as pd
import io

from config.settings import setup_page
from modules.data_loader import DataLoader
from modules.basic_analysis import BasicAnalysis
from modules.missing_analysis import MissingAnalysis
from modules.numeric_analysis import NumericAnalysis
from modules.categorical_analysis import CategoricalAnalysis
from modules.cat_test import CategoricalAnalysisTest
from modules.cat_analysis import CatAnalysis
from modules.correlation_analysis import CorrelationAnalysis
from modules.outlier_analysis import OutlierAnalysis
from modules.outler_test import OutlierAnalysisTest
from modules.data_processing import DataProcessor
from modules.report_generator import ReportGenerator

def main():
    """Основная функция приложения"""
    # Настройка страницы
    setup_page()
    
    st.title("Автоматизированный инструмент для разведочного анализа данных")
    
    # Инициализация session_state
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'processed_df' not in st.session_state:
        st.session_state.processed_df = None
    
    # Боковая панель для загрузки данных
    st.sidebar.header("Загрузка данных")
    
    # Загрузка данных
    df = load_data()
    
    if df is not None:
        # Сохраняем в session_state
        st.session_state.df = df.copy()
        st.session_state.processed_df = df.copy()
        
        # Инициализация модулей анализа
        basic_analysis = BasicAnalysis(df)
        missing_analysis = MissingAnalysis(df)
        numeric_analysis = NumericAnalysis(df)

        categorical_analysis = CategoricalAnalysisTest(df)

        correlation_analysis = CorrelationAnalysis(df)
        outlier_analysis = OutlierAnalysis(df)
        data_processor = DataProcessor(df)
        
        # Показ базовой информации
        basic_analysis.display_basic_info()
        
        # Создание вкладок для разных видов анализа
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Пропуски", 
            "Числовые данные", 
            "Категориальные данные", 
            "Корреляции", 
            "Выбросы",
            "Обработка данных"
        ])
        
        with tab1:
            missing_analysis.analyze_missing_values()
        
        with tab2:
            numeric_analysis.analyze_numeric_features()
        
        with tab3:
            categorical_analysis.analyze_categorical_features()
        
        with tab4:
            correlation_analysis.analyze_correlations()

        with tab5:
            outlier_analysis.analyze_outliers()
            
        with tab6:
            st.session_state.processed_df = data_processor.process_data_interface()
        
        # Боковая панель для отчетов и скачивания
        st.sidebar.header("Отчетность и экспорт")
        
        # Генерация отчета
        if st.sidebar.button("Сгенерировать полный отчет", type="primary"):
            report_generator = ReportGenerator(df)
            report_html = report_generator.generate_report()
            
            # Сохраняем отчет в session_state
            st.session_state.report_html = report_html
            
            # Показываем отчет
            st.sidebar.success("Отчет сгенерирован!")
            with st.expander("Просмотреть отчет", expanded=False):
                st.components.v1.html(report_html, height=600, scrolling=True)
            
            # Кнопка скачивания отчета
            st.sidebar.download_button(
                label="⬇Скачать HTML отчет",
                data=report_html,
                file_name="eda_report.html",
                mime="text/html"
            )
        
        # Скачивание обработанных данных
        if st.session_state.processed_df is not None:
            csv_data = st.session_state.processed_df.to_csv(index=False).encode('utf-8')
            st.sidebar.download_button(
                label="Скачать обработанные данные (CSV)",
                data=csv_data,
                file_name="processed_data.csv",
                mime="text/csv"
            )

def load_data():
    """Загрузка данных с улучшенным функционалом"""
    
    uploaded_file = st.sidebar.file_uploader(
        "Загрузите файл данных", 
        type=['csv', 'xlsx', 'xls'],
        key='file_uploader'
    )
        
    if uploaded_file is not None:
        df = DataLoader.load_uploaded_file(uploaded_file)
        if df is not None:
            st.sidebar.success(f"Загружено: {uploaded_file.name}")
            return df
    
    return None

if __name__ == "__main__":
    main()