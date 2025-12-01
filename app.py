"""Главный файл приложения AutoEDA"""
import streamlit as st

from config.settings import setup_page
from modules.data_loader import DataLoader
from modules.basic_analysis import BasicAnalysis
from modules.missing_analysis import MissingAnalysis
from modules.numeric_analysis import NumericAnalysis
from modules.categorical_analysis import CategoricalAnalysis
from modules.correlation_analysis import CorrelationAnalysis

# Добавьте в импорты:
from modules.outlier_analysis import OutlierAnalysis

def main():
    """Основная функция приложения"""
    # Настройка страницы
    setup_page()
    
    st.title("Автоматизированный инструмент для разведочного анализа данных")
    
    # Боковая панель для загрузки данных
    st.sidebar.header("Загрузка данных")
    
    # Загрузка данных
    df = load_data()
    
    if df is not None:
        # Инициализация модулей анализа
        basic_analysis = BasicAnalysis(df)
        missing_analysis = MissingAnalysis(df)
        numeric_analysis = NumericAnalysis(df)
        categorical_analysis = CategoricalAnalysis(df)
        correlation_analysis = CorrelationAnalysis(df)
        outlier_analysis = OutlierAnalysis(df)
        
        # Показ базовой информации
        basic_analysis.display_basic_info()
        
        # Создание вкладок для разных видов анализа
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Пропуски", 
            "Числовые данные", 
            "Категориальные данные", 
            "Корреляции", 
            "Выбросы"
        ])

        
        with tab1:
            missing_analysis.analyze_missing_values()
        
        with tab2:
            numeric_analysis.analyze_numeric_features()
        
        with tab3:
            categorical_analysis.analyze_categorical_features()
        
        with tab4:
            correlation_analysis.analyze_correlations()

        with tab5:  # Теперь это вкладка "Выбросы"
            outlier_analysis.analyze_outliers()
        
        # Кнопка для генерации отчета
        st.sidebar.header("Генерация отчета")
        if st.sidebar.button("Сгенерировать полный отчет"):
            with st.spinner("Генерация отчета..."):
                st.success("Отчет сгенерирован! (В реальном приложении здесь бы создавался файл отчета)")
        

def load_data():
    uploaded_file = st.sidebar.file_uploader(
        "Загрузите CSV файл", 
        type=['csv'],
        key='file_uploader'
    )
    if uploaded_file is not None:
        return DataLoader.load_uploaded_file(uploaded_file)
    else:
        st.info("Пожалуйста, загрузите CSV файл")
        return None

if __name__ == "__main__":
    main()