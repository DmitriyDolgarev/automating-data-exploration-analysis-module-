import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from scipy import stats
import io
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Настройка страницы
st.set_page_config(
    page_title="AutoEDA - Automated Exploratory Data Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AutoEDA:
    def __init__(self, df):
        self.df = df.copy()
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        self.datetime_cols = self.df.select_dtypes(include=['datetime64']).columns.tolist()
        
    def basic_info(self):
        """Базовая информация о датасете"""
        st.subheader("📋 Базовая информация о данных")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Количество строк", self.df.shape[0])
        with col2:
            st.metric("Количество столбцов", self.df.shape[1])
        with col3:
            st.metric("Пропущенные значения", self.df.isnull().sum().sum())
        with col4:
            st.metric("Дубликаты", self.df.duplicated().sum())
        
        # Информация о типах данных
        st.write("**Типы данных:**")
        dtype_info = pd.DataFrame(self.df.dtypes.value_counts()).reset_index()
        dtype_info.columns = ['Тип данных', 'Количество']
        st.dataframe(dtype_info, use_container_width=True)
    
    def missing_analysis(self):
        """Анализ пропущенных значений"""
        st.subheader("🔍 Анализ пропущенных значений")
        
        if self.df.isnull().sum().sum() == 0:
            st.success("✅ В данных нет пропущенных значений!")
            return
        
        # Матрица пропущенных значений
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(self.df.isnull(), yticklabels=False, cbar=True, cmap='viridis', ax=ax)
        ax.set_title('Матрица пропущенных значений')
        st.pyplot(fig)
        
        # Статистика пропусков по столбцам
        missing_stats = pd.DataFrame({
            'Столбец': self.df.columns,
            'Пропуски': self.df.isnull().sum().values,
            'Доля пропусков (%)': (self.df.isnull().sum().values / len(self.df) * 100).round(2)
        })
        missing_stats = missing_stats[missing_stats['Пропуски'] > 0].sort_values('Доля пропусков (%)', ascending=False)
        
        st.write("**Статистика пропусков по столбцам:**")
        st.dataframe(missing_stats, use_container_width=True)
        
        # Генерация инсайтов
        high_missing = missing_stats[missing_stats['Доля пропусков (%)'] > 50]
        if not high_missing.empty:
            st.warning(f"⚠️ В столбцах {', '.join(high_missing['Столбец'].tolist())} более 50% пропущенных значений!")
    
    def numeric_analysis(self):
        """Анализ числовых признаков"""
        if not self.numeric_cols:
            st.info("ℹ️ В данных нет числовых столбцов для анализа")
            return
            
        st.subheader("🔢 Анализ числовых признаков")
        
        # Описательная статистика
        st.write("**Описательная статистика:**")
        desc_stats = self.df[self.numeric_cols].describe().T
        desc_stats['mode'] = [self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else np.nan for col in self.numeric_cols]
        desc_stats['variance'] = [self.df[col].var() for col in self.numeric_cols]
        desc_stats['skewness'] = [self.df[col].skew() for col in self.numeric_cols]
        st.dataframe(desc_stats, use_container_width=True)
        
        # Визуализации для числовых признаков
        selected_num_col = st.selectbox("Выберите числовой столбец для детального анализа:", self.numeric_cols)
        
        if selected_num_col:
            col1, col2 = st.columns(2)
            
            with col1:
                # Гистограмма
                fig = px.histogram(self.df, x=selected_num_col, 
                                 title=f'Распределение {selected_num_col}',
                                 marginal='box')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Box plot
                fig = px.box(self.df, y=selected_num_col, 
                           title=f'Box plot {selected_num_col}')
                st.plotly_chart(fig, use_container_width=True)
            
            # Анализ выбросов
            Q1 = self.df[selected_num_col].quantile(0.25)
            Q3 = self.df[selected_num_col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = self.df[(self.df[selected_num_col] < lower_bound) | (self.df[selected_num_col] > upper_bound)]
            
            st.write(f"**Анализ выбросов для {selected_num_col}:**")
            st.write(f"- Нижняя граница: {lower_bound:.2f}")
            st.write(f"- Верхняя граница: {upper_bound:.2f}")
            st.write(f"- Количество выбросов: {len(outliers)} ({len(outliers)/len(self.df)*100:.2f}%)")
    
    def categorical_analysis(self):
        """Анализ категориальных признаков"""
        if not self.categorical_cols:
            st.info("ℹ️ В данных нет категориальных столбцов для анализа")
            return
            
        st.subheader("📊 Анализ категориальных признаков")
        
        selected_cat_col = st.selectbox("Выберите категориальный столбец для анализа:", self.categorical_cols)
        
        if selected_cat_col:
            col1, col2 = st.columns(2)
            
            with col1:
                # Столбчатая диаграмма
                value_counts = self.df[selected_cat_col].value_counts().head(10)
                fig = px.bar(x=value_counts.index, y=value_counts.values,
                           title=f'Топ-10 значений в {selected_cat_col}',
                           labels={'x': selected_cat_col, 'y': 'Количество'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Круговая диаграмма
                top_values = self.df[selected_cat_col].value_counts().head(8)
                fig = px.pie(values=top_values.values, names=top_values.index,
                           title=f'Распределение {selected_cat_col} (топ-8)')
                st.plotly_chart(fig, use_container_width=True)
            
            # Статистика по категориальному признаку
            st.write("**Статистика по категориальному признаку:**")
            cat_stats = pd.DataFrame({
                'Метрика': ['Уникальные значения', 'Самое частое значение', 'Частота самого частого значения'],
                'Значение': [
                    self.df[selected_cat_col].nunique(),
                    self.df[selected_cat_col].mode()[0] if len(self.df[selected_cat_col].mode()) > 0 else 'N/A',
                    self.df[selected_cat_col].value_counts().iloc[0] if len(self.df[selected_cat_col].value_counts()) > 0 else 0
                ]
            })
            st.dataframe(cat_stats, use_container_width=True)
    
    def correlation_analysis(self):
        """Анализ корреляций"""
        if len(self.numeric_cols) < 2:
            st.info("ℹ️ Для анализа корреляций нужно как минимум 2 числовых столбца")
            return
            
        st.subheader("📈 Анализ корреляций")
        
        # Матрица корреляций
        corr_matrix = self.df[self.numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu_r',
            zmin=-1,
            zmax=1,
            hoverongaps=False
        ))
        fig.update_layout(title='Матрица корреляций (Heatmap)')
        st.plotly_chart(fig, use_container_width=True)
        
        # Поиск сильных корреляций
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
        
        if strong_correlations:
            st.write("**Сильные корреляции (|r| > 0.7):**")
            strong_corr_df = pd.DataFrame(strong_correlations)
            st.dataframe(strong_corr_df, use_container_width=True)
            
            # Генерация инсайтов
            for corr in strong_correlations:
                if corr['Корреляция'] > 0.7:
                    st.info(f"💡 Наблюдается сильная положительная корреляция между {corr['Признак 1']} и {corr['Признак 2']} (r = {corr['Корреляция']})")
                elif corr['Корреляция'] < -0.7:
                    st.info(f"💡 Наблюдается сильная отрицательная корреляция между {corr['Признак 1']} и {corr['Признак 2']} (r = {corr['Корреляция']})")
        
        # Scatter plot для сильно коррелирующих признаков
        if strong_correlations:
            col1, col2 = st.columns(2)
            with col1:
                x_feature = st.selectbox("Выберите признак X:", self.numeric_cols, key='scatter_x')
            with col2:
                y_feature = st.selectbox("Выберите признак Y:", self.numeric_cols, key='scatter_y')
            
            if x_feature != y_feature:
                fig = px.scatter(self.df, x=x_feature, y=y_feature,
                               title=f'Scatter plot: {x_feature} vs {y_feature}',
                               trendline='ols')
                st.plotly_chart(fig, use_container_width=True)
    
    def advanced_analysis(self):
        """Продвинутый анализ"""
        st.subheader("🧠 Продвинутый анализ")
        
        # Анализ мультиколлинеарности (VIF)
        if len(self.numeric_cols) >= 2:
            st.write("**Анализ мультиколлинеарности (VIF):**")
            
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            from statsmodels.tools.tools import add_constant
            
            # Убираем пропуски для расчета VIF
            numeric_data = self.df[self.numeric_cols].dropna()
            if len(numeric_data) > 0:
                X = add_constant(numeric_data)
                vif_data = pd.DataFrame()
                vif_data["Признак"] = X.columns
                vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
                
                high_vif = vif_data[vif_data['VIF'] > 10]
                if not high_vif.empty:
                    st.warning("⚠️ Обнаружены признаки с высокой мультиколлинеарностью (VIF > 10):")
                    st.dataframe(high_vif, use_container_width=True)
                else:
                    st.success("✅ Признаки не демонстрируют сильной мультиколлинеарности")
                
                st.dataframe(vif_data, use_container_width=True)
        
        # Проверка на нормальность распределения
        if self.numeric_cols:
            st.write("**Проверка на нормальность распределения (тест Шапиро-Уилка):**")
            normality_results = []
            for col in self.numeric_cols[:5]:  # Ограничиваем количество для производительности
                data = self.df[col].dropna()
                if len(data) >= 3 and len(data) <= 5000:  # Тест работает для 3-5000 наблюдений
                    stat, p_value = stats.shapiro(data)
                    normality_results.append({
                        'Признак': col,
                        'p-value': round(p_value, 4),
                        'Нормальное распределение': 'Да' if p_value > 0.05 else 'Нет'
                    })
            
            if normality_results:
                normality_df = pd.DataFrame(normality_results)
                st.dataframe(normality_df, use_container_width=True)
    
    def generate_insights(self):
        """Генерация автоматических инсайтов"""
        st.subheader("💡 Автоматические инсайты")
        
        insights = []
        
        # Анализ пропусков
        missing_percentage = (self.df.isnull().sum().sum() / (self.df.shape[0] * self.df.shape[1])) * 100
        if missing_percentage > 20:
            insights.append(f"⚠️ В данных высокий уровень пропусков: {missing_percentage:.1f}% от всех значений")
        elif missing_percentage > 0:
            insights.append(f"ℹ️ В данных есть пропущенные значения: {missing_percentage:.1f}% от всех значений")
        else:
            insights.append("✅ Пропущенные значения отсутствуют")
        
        # Анализ числовых признаков
        if self.numeric_cols:
            skewed_features = []
            for col in self.numeric_cols:
                skewness = self.df[col].skew()
                if abs(skewness) > 1:
                    skewed_features.append((col, skewness))
            
            if skewed_features:
                most_skewed = max(skewed_features, key=lambda x: abs(x[1]))
                insights.append(f"📊 Признак '{most_skewed[0]}' имеет асимметричное распределение (скошенность: {most_skewed[1]:.2f})")
        
        # Анализ категориальных признаков
        if self.categorical_cols:
            high_cardinality = []
            for col in self.categorical_cols:
                unique_ratio = self.df[col].nunique() / len(self.df)
                if unique_ratio > 0.5:
                    high_cardinality.append((col, self.df[col].nunique()))
            
            if high_cardinality:
                insights.append(f"🎯 Обнаружены категориальные признаки с высокой кардинальностью (много уникальных значений)")
        
        # Вывод инсайтов
        for insight in insights:
            st.write(insight)

def main():
    st.title("📊 AutoEDA - Automated Exploratory Data Analysis")
    st.markdown("""
    **Автоматизированный инструмент для разведочного анализа данных**
    
    Загрузите ваш CSV-файл для автоматического анализа или используйте демо-данные для тестирования.
    """)
    
    # Боковая панель для загрузки данных
    st.sidebar.header("📁 Загрузка данных")
    
    use_demo_data = st.sidebar.checkbox("Использовать демо-данные", value=True)
    
    uploaded_file = None
    if not use_demo_data:
        uploaded_file = st.sidebar.file_uploader("Загрузите CSV файл", type=['csv'])
    
    df = None
    
    if use_demo_data:
        # Загрузка демо-данных
        dataset_choice = st.sidebar.selectbox(
            "Выберите демо-датасет:",
            ["Titanic", "Iris", "Housing Prices", "Tips"]
        )
        
        try:
            if dataset_choice == "Titanic":
                df = sns.load_dataset('titanic')
            elif dataset_choice == "Iris":
                df = sns.load_dataset('iris')
            elif dataset_choice == "Housing Prices":
                df = pd.read_csv('https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv')
            elif dataset_choice == "Tips":
                df = sns.load_dataset('tips')
        except:
            st.error("Ошибка при загрузке демо-данных. Пожалуйста, загрузите свой файл.")
            return
    else:
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.sidebar.success("Файл успешно загружен!")
            except Exception as e:
                st.error(f"Ошибка при чтении файла: {e}")
                return
        else:
            st.info("👈 Пожалуйста, загрузите CSV файл или используйте демо-данные")
            return
    
    if df is not None:
        # Инициализация анализатора
        eda = AutoEDA(df)
        
        # Показ базовой информации
        eda.basic_info()
        
        # Создание вкладок для разных видов анализа
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🔍 Пропуски", 
            "🔢 Числовые данные", 
            "📊 Категориальные данные", 
            "📈 Корреляции", 
            "🧠 Продвинутый анализ",
            "💡 Инсайты"
        ])
        
        with tab1:
            eda.missing_analysis()
        
        with tab2:
            eda.numeric_analysis()
        
        with tab3:
            eda.categorical_analysis()
        
        with tab4:
            eda.correlation_analysis()
        
        with tab5:
            eda.advanced_analysis()
        
        with tab6:
            eda.generate_insights()
        
        # Кнопка для генерации отчета
        st.sidebar.header("📊 Генерация отчета")
        if st.sidebar.button("Сгенерировать полный отчет"):
            with st.spinner("Генерация отчета..."):
                # Здесь можно добавить генерацию HTML/PDF отчета
                st.success("Отчет сгенерирован! (В реальном приложении здесь бы создавался файл отчета)")
        
        # Информация о разработке
        st.sidebar.header("ℹ️ О приложении")
        st.sidebar.info("""
        **AutoEDA** - дипломный проект по разработке программного модуля для автоматизации разведочного анализа данных.
        
        **Функциональность:**
        - Базовый анализ данных
        - Визуализация распределений
        - Анализ корреляций
        - Обнаружение выбросов
        - Генерация инсайтов
        
        **Технологии:** Python, Streamlit, Pandas, Plotly, Seaborn
        """)

if __name__ == "__main__":
    main()