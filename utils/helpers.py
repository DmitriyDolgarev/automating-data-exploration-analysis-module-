"""Вспомогательные функции"""
import pandas as pd

def get_data_types(df):
    """Получение информации о типах данных"""
    return {
        'numeric': df.select_dtypes(include=['number']).columns.tolist(),
        'categorical': df.select_dtypes(include=['object', 'category']).columns.tolist(),
        'datetime': df.select_dtypes(include=['datetime64']).columns.tolist()
    }

def format_percentage(value, total):
    """Форматирование процентов"""
    return (value / total * 100) if total > 0 else 0