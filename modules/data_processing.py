"""Модуль обработки данных"""
import pandas as pd
import numpy as np
import streamlit as st
import io

class DataProcessor:
    def __init__(self, df):
        self.df = df
        self.processed_df = df.copy()
    
    def process_data_interface(self):
        """Интерфейс для обработки данных"""
        st.subheader("Обработка данных")
        
        if st.checkbox("Показать предпросмотр данных до обработки"):
            st.dataframe(self.df.head(), width='stretch')
        
        # Обработка пропущенных значений
        st.write("###Обработка пропущенных значений")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Выбор столбцов для обработки
            columns_with_missing = self.df.columns[self.df.isnull().any()].tolist()
            
            if columns_with_missing:
                selected_columns = st.multiselect(
                    "Выберите столбцы для обработки пропусков:",
                    columns_with_missing,
                    default=columns_with_missing
                )
                
                if selected_columns:
                    st.write(f"**Пропуски в выбранных столбцах:**")
                    missing_info = pd.DataFrame({
                        'Столбец': selected_columns,
                        'Пропуски': [self.df[col].isnull().sum() for col in selected_columns],
                        'Тип': [str(self.df[col].dtype) for col in selected_columns]
                    })
                    st.dataframe(missing_info, width='stretch')
            
            else:
                st.success("Нет столбцов с пропущенными значениями")
                selected_columns = []
        
        with col2:
            # Выбор метода обработки
            if selected_columns:
                st.write("**Выберите метод обработки:**")
                
                method = st.radio(
                    "Метод обработки пропусков:",
                    ["Удалить строки", "Заполнить средним", "Заполнить медианой", 
                     "Заполнить модой", "Заполнить константой", "Интерполяция"],
                    key='missing_method'
                )
                
                if method == "Заполнить константой":
                    constant_value = st.text_input("Введите значение для заполнения:", "0")
                
                if st.button("Применить обработку пропусков", type="primary"):
                    self._handle_missing_values(selected_columns, method, 
                                               constant_value if method == "Заполнить константой" else None)
                    st.success("Обработка пропусков применена!")
                    st.rerun()
        
        # Предпросмотр обработанных данных
        st.write("###Предпросмотр обработанных данных")
        
        col5, col6 = st.columns(2)
        
        with col5:
            if st.checkbox("Показать первые 10 строк"):
                st.dataframe(self.processed_df.head(10), width='stretch')
        
        with col6:
            if st.checkbox("Показать основную информацию"):
                buffer = io.StringIO()
                self.processed_df.info(buf=buffer)
                info_text = buffer.getvalue()
                st.text_area("Информация о данных:", info_text, height=200)
        
        # Статистика изменений
        st.write("###Статистика изменений")
        
        changes = self._get_changes_statistics()
        changes_df = pd.DataFrame(changes)
        st.dataframe(changes_df, width='stretch')
        
        return self.processed_df
    
    def _handle_missing_values(self, columns, method, constant_value=None):
        """Обработка пропущенных значений"""
        for col in columns:
            if method == "Удалить строки":
                self.processed_df = self.processed_df.dropna(subset=[col])
            
            elif method == "Заполнить средним":
                if pd.api.types.is_numeric_dtype(self.processed_df[col]):
                    self.processed_df[col] = self.processed_df[col].fillna(
                        self.processed_df[col].mean()
                    )
            
            elif method == "Заполнить медианой":
                if pd.api.types.is_numeric_dtype(self.processed_df[col]):
                    self.processed_df[col] = self.processed_df[col].fillna(
                        self.processed_df[col].median()
                    )
            
            elif method == "Заполнить модой":
                mode_value = self.processed_df[col].mode()
                if not mode_value.empty:
                    self.processed_df[col] = self.processed_df[col].fillna(mode_value[0])
            
            elif method == "Заполнить константой":
                try:
                    # Пробуем преобразовать к числу
                    const_val = float(constant_value) if constant_value.replace('.', '', 1).isdigit() else constant_value
                    self.processed_df[col] = self.processed_df[col].fillna(const_val)
                except:
                    self.processed_df[col] = self.processed_df[col].fillna(constant_value)
            
            elif method == "Интерполяция":
                self.processed_df[col] = self.processed_df[col].interpolate(method='linear')
    
    def _get_changes_statistics(self):
        """Получение статистики изменений"""
        changes = []
        
        # Пропуски
        original_missing = self.df.isnull().sum().sum()
        processed_missing = self.processed_df.isnull().sum().sum()
        
        # Размерность
        original_shape = self.df.shape
        processed_shape = self.processed_df.shape
        
        changes.append({
            'Параметр': 'Количество строк',
            'До': original_shape[0],
            'После': processed_shape[0],
            'Изменение': processed_shape[0] - original_shape[0]
        })
        
        changes.append({
            'Параметр': 'Количество столбцов',
            'До': original_shape[1],
            'После': processed_shape[1],
            'Изменение': processed_shape[1] - original_shape[1]
        })
        
        changes.append({
            'Параметр': 'Пропущенные значения',
            'До': original_missing,
            'После': processed_missing,
            'Изменение': processed_missing - original_missing
        })
        
        return changes