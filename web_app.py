import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import time

from algorithms.predict import RideBookingPredictor
from datasets.download_data import load_data, preprocess_data, get_feature_info

st.set_page_config(
    page_title="🎯 NCR Ride Booking Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stButton > button {
        background-color: #FF6B35;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: bold;
        border: none;
    }
    .stButton > button:hover {
        background-color: #E55A2B;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #FF6B35;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .sidebar-header {
        background-color: #FF6B35;
        color: white;
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 20px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return RideBookingPredictor()

def main():
    with st.sidebar:
        st.markdown('<div class="sidebar-header"><h2>🚗 NCR Ride Predictor</h2></div>', unsafe_allow_html=True)

        st.markdown("### 🎯 Навигация")
        page = st.radio("Выберите страницу:", [
            "🏠 Главная",
            "📊 Индивидуальное предсказание",
            "📁 Пакетное предсказание"
        ])

        st.markdown("---")
        st.markdown("### 📋 Модель")

        predictor = load_predictor()
        if predictor.model_data:
            model_name = predictor.model_data['model_name']
            r2_score = predictor.model_data['metrics']['Test R2']
            mae_score = predictor.model_data['metrics']['Test MAE']

            st.success(f"✅ Модель: {model_name.upper()}")
            st.metric("Test R²", f"{r2_score:.3f}")
            st.metric("Test MAE", f"${mae_score:.2f}")
        else:
            st.error("❌ Модель не найдена. Запустите обучение: `python main.py train`")

        st.markdown("---")
        st.markdown("### 🔗 Быстрые ссылки")
        st.code("python main.py train")
        st.code("python main.py predict")

    if page == "🏠 Главная":
        show_home_page()

    elif page == "📊 Индивидуальное предсказание":
        show_single_prediction_page(predictor)

    elif page == "📁 Пакетное предсказание":
        show_batch_prediction_page(predictor)

def show_home_page():
    st.title("🎯 NCR Ride Booking Price Prediction System")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ## 🚗 О системе

        **NCR Ride Booking Price Predictor** - это интеллектуальная система машинного обучения,
        разработанная для предсказания стоимости поездок на основе различных характеристик бронирования.

        ### ✨ Возможности:
        - 🎯 **Точное предсказание** стоимости поездки
        - 📊 **Индивидуальные предсказания** с ручным вводом данных
        - 📁 **Пакетная обработка** CSV файлов (первые 20 записей)
        - 🎨 **Современный веб-интерфейс**

        ### 🤖 Используемые модели:
        - Linear Regression (линейная регрессия)
        - Random Forest (случайный лес)
        - Gradient Boosting (градиентный бустинг)

        ### 📊 Данные:
        - 150,000+ записей бронирований
        - Множество признаков (расстояние, рейтинги, время и др.)
        - Диапазон стоимости: $50 - $4,277
        """)

    with col2:
        st.markdown("### 🎯 Как использовать:")

        st.info("1️⃣ **Подготовка**\nСначала обучите модель командой:\n`python main.py train`")

        st.success("2️⃣ **Предсказание**\nИспользуйте боковую панель для навигации между режимами")

        st.code("""
# Пример предсказания:
booking_data = {
    'Avg VTAT': 15.5,      # Время ожидания транспорта
    'Avg CTAT': 25.3,      # Время завершения поездки
    'Ride Distance': 35.2, # Расстояние (км)
    'Driver Ratings': 4.6, # Рейтинг водителя
    'Customer Rating': 4.8 # Рейтинг пассажира
}
        """)

        if st.button("🚀 Быстрое предсказание примера"):
            predictor = load_predictor()
            if predictor.model_data:
                example_data = {
                    'Avg VTAT': 15.5,
                    'Avg CTAT': 25.3,
                    'Ride Distance': 35.2,
                    'Driver Ratings': 4.6,
                    'Customer Rating': 4.8
                }

                with st.spinner("Предсказание..."):
                    time.sleep(1)
                    prediction = predictor.predict_booking_value(example_data)

                if prediction is not None:
                    st.markdown("---")
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    st.markdown("### 🎉 Результат:")
                    st.metric("Предсказанная стоимость", f"${prediction[0]:.2f}")

                    if prediction[0] > 150:
                        st.info("💰 Высокая стоимость - возможно дальняя поездка или премиум сервис")
                    elif prediction[0] > 75:
                        st.info("💰 Средняя стоимость - обычная поездка")
                    else:
                        st.info("💰 Низкая стоимость - короткая поездка")
                    st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.error("Сначала обучите модель!")

def show_single_prediction_page(predictor):
    st.title("📊 Индивидуальное предсказание стоимости поездки")
    st.markdown("---")

    if not predictor.model_data:
        st.error("❌ Модель не найдена. Сначала запустите обучение командой: `python main.py train`")
        return

    st.markdown("""
    ### 📝 Введите характеристики поездки

    Заполните форму с данными о планируемой поездке для получения прогноза стоимости.
    """)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🚗 Основная информация")

        df = load_data()
        ride_distance = st.number_input(
            "Расстояние поездки (км)",
            min_value=0.1,
            max_value=200.0,
            value=df['Ride Distance'].median() if 'Ride Distance' in df.columns else 20.0,
            step=0.1,
            help="Расстояние от точки отправления до назначения"
        )

        vehicle_type = st.selectbox(
            "Тип транспорта",
            ["Standard", "Premium", "SUV", "Bike"],
            help="Тип выбранного автомобиля"
        )

        payment_method = st.selectbox(
            "Способ оплаты",
            ["Cash", "UPI", "Credit Card", "Debit Card"],
            help="Предпочитаемый способ оплаты"
        )

    with col2:
        st.markdown("#### 👥 Рейтинги и время")

        driver_rating = st.slider(
            "Рейтинг водителя",
            min_value=1.0,
            max_value=5.0,
            value=df['Driver Ratings'].median() if 'Driver Ratings' in df.columns else 4.5,
            step=0.1,
            help="Рейтинг водителя от 1 до 5"
        )

        customer_rating = st.slider(
            "Ваш рейтинг",
            min_value=1.0,
            max_value=5.0,
            value=df['Customer Rating'].median() if 'Customer Rating' in df.columns else 4.7,
            step=0.1,
            help="Ваш пассажирский рейтинг от 1 до 5"
        )

        avg_vtat = st.number_input(
            "Время ожидания транспорта (мин)",
            min_value=1.0,
            max_value=120.0,
            value=df['Avg VTAT'].median() if 'Avg VTAT' in df.columns else 10.0,
            step=0.1,
            help="Ожидаемое время прибытия автомобиля"
        )

        avg_ctat = st.number_input(
            "Общее время поездки (мин)",
            min_value=5.0,
            max_value=300.0,
            value=df['Avg CTAT'].median() if 'Avg CTAT' in df.columns else 25.0,
            step=0.1,
            help="Общее время с момента подачи до завершения"
        )

    cancelled_customer = st.number_input("Отменено пассажиром", value=0.0, min_value=0.0, help="Количество отмен пассажиром")
    cancelled_driver = st.number_input("Отменено водителем", value=0.0, min_value=0.0, help="Количество отмен водителем")
    incomplete_rides = st.number_input("Незавершенные поездки", value=0.0, min_value=0.0, help="Количество незавершенных поездок")

    if st.button("🔮 Предсказать стоимость", type="primary"):
        with st.spinner("Анализ данных и предсказание стоимости..."):
            time.sleep(2)

            input_data = {
                'Avg VTAT': avg_vtat,
                'Avg CTAT': avg_ctat,
                'Ride Distance': ride_distance,
                'Driver Ratings': driver_rating,
                'Customer Rating': customer_rating,
                'Cancelled Rides by Customer': cancelled_customer,
                'Cancelled Rides by Driver': cancelled_driver,
                'Incomplete Rides': incomplete_rides,
                f'Vehicle Type_{vehicle_type}': 1,
                f'Payment Method_{payment_method}': 1,
                'Booking Status_Completed': 1
            }

            prediction = predictor.predict_booking_value(input_data)

            if prediction is not None:
                col3, col4, col5 = st.columns(3)

                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("💰 Предсказанная стоимость", f"${prediction[0]:.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    avg_target = df['Booking Value'].mean() if 'Booking Value' in df.columns else 150
                    difference = prediction[0] - avg_target
                    st.metric("Отклонение от среднего", f"{difference:+.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col5:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    confidence = "Высокая" if abs(difference) < 50 else "Средняя" if abs(difference) < 150 else "Низкая"
                    st.metric("Достоверность прогноза", confidence)
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("### 📈 Анализ предсказания")

                col6, col7 = st.columns(2)

                with col6:
                    st.info("🎯 Факторы, влияющие на стоимость:")
                    factors = []
                    if ride_distance > 50: factors.append("🐌 Большое расстояние")
                    if driver_rating > 4.5: factors.append("⭐ Высокий рейтинг водителя")
                    if customer_rating > 4.5: factors.append("👑 Высокий рейтинг пассажира")
                    if vehicle_type in ['Premium', 'SUV']: factors.append("🚗 Премиум транспорт")
                    if payment_method in ['Credit Card', 'UPI']: factors.append("💳 Электронная оплата")

                    if factors:
                        for factor in factors:
                            st.write(f"• {factor}")
                    else:
                        st.write("• Стандартные условия поездки")

                with col7:
                    if prediction[0] > 200:
                        st.success("💎 Премиум поездка - высокая стоимость оправдана качеством")
                    elif prediction[0] > 100:
                        st.info("💰 Средняя стоимость - хорошее соотношение цена/качество")
                    else:
                        st.info("💵 Экономная поездка - оптимальный выбор для коротких расстояний")

                with st.expander("ℹ️ Дополнительная информация"):
                    st.write("**Модель:**", predictor.model_data['model_name'].upper())
                    st.write("**Признаки:**", len(predictor.feature_names))
                    st.write("**Диапазон стоимостей в данных:** $50 - $4,277")
                    st.write("**Предсказание основано на анализе 150,000+ поездок**")

            else:
                st.error("❌ Не удалось выполнить предсказание. Проверьте входные данные.")

def show_batch_prediction_page(predictor):
    st.title("📁 Пакетное предсказание стоимости поездок")
    st.markdown("---")

    if not predictor.model_data:
        st.error("❌ Модель не найдена. Сначала запустите обучение командой: `python main.py train`")
        return

    st.markdown("""
    ### 📤 Загрузите CSV файл с данными о поездках

    Файл должен содержать колонки аналогичные тренировочным данным.
    Система предскажет стоимость для **первых 20 записей** файла.
    """)

    uploaded_file = st.file_uploader(
        "Выберите CSV файл",
        type=['csv'],
        help="Загрузите файл с данными о поездках для предсказания стоимости"
    )

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Файл загружен успешно! Размер: {len(df)} записей, {len(df.columns)} колонок")

            st.markdown("### 👁️ Превью данных:")
            st.dataframe(df.head(), use_container_width=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Количество записей", len(df))
            with col2:
                numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
                st.metric("Числовых колонок", numeric_cols)
            with col3:
                categorical_cols = len(df.select_dtypes(exclude=[np.number]).columns)
                st.metric("Категориальных колонок", categorical_cols)

            if st.button("🔮 Выполнить предсказания", type="primary"):
                with st.spinner("Обработка данных и предсказания..."):

                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    predictions = []

                    df_to_process = df.head(20)
                    total_records = len(df_to_process)

                    for i, (_, row) in enumerate(df_to_process.iterrows()):
                        progress = (i + 1) / total_records
                        progress_bar.progress(progress)
                        status_text.text(f"Обработка записи {i+1}/{total_records}")

                        try:
                            prediction = predictor.predict_booking_value(row.to_dict())
                            predictions.append(prediction[0] if prediction is not None else np.nan)
                        except Exception as e:
                            predictions.append(np.nan)
                            st.warning(f"Ошибка в записи {i+1}: {str(e)}")

                    progress_bar.empty()
                    status_text.empty()

                    df_to_process = df_to_process.copy()
                    df_to_process['Predicted Booking Value'] = predictions

                    st.info(f"📊 Обработано первых {total_records} записей из {len(df)} загруженных")

                    df['Predicted Booking Value'] = np.nan
                    df.loc[:len(predictions)-1, 'Predicted Booking Value'] = predictions

                    st.markdown("---")
                    st.markdown("### 🎯 Результаты предсказаний")

                    valid_predictions = [p for p in predictions if not np.isnan(p)]
                    if valid_predictions:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Успешных предсказаний", len(valid_predictions))
                        with col2:
                            st.metric("Средняя стоимость", f"${np.mean(valid_predictions):.2f}")
                        with col3:
                            st.metric("Мин. стоимость", f"${np.min(valid_predictions):.2f}")
                        with col4:
                            st.metric("Макс. стоимость", f"${np.max(valid_predictions):.2f}")

                    st.markdown("#### 📋 Таблица с предсказаниями:")
                    st.dataframe(df[['Predicted Booking Value']], use_container_width=True)

                    csv_result = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Скачать результаты (CSV)",
                        data=csv_result,
                        file_name="ride_predictions.csv",
                        mime="text/csv",
                        type="primary"
                    )

                    st.markdown("#### 📊 Распределение предсказанных стоимостей:")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.histplot(valid_predictions, bins=30, ax=ax, color='#FF6B35')
                    ax.set_xlabel('Предсказанная стоимость ($)')
                    ax.set_ylabel('Количество поездок')
                    ax.set_title('Распределение стоимости поездок')
                    st.pyplot(fig)

        except Exception as e:
            st.error(f"❌ Ошибка при обработке файла: {str(e)}")
            st.info("💡 Убедитесь, что файл имеет правильный CSV формат и содержит необходимые колонки")

    else:
        st.markdown("### 📋 Пример формата файла:")
        example_df = pd.DataFrame({
            'Ride Distance': [25.5, 15.2, 45.8],
            'Avg VTAT': [12.3, 8.7, 18.5],
            'Avg CTAT': [28.4, 22.1, 55.8],
            'Driver Ratings': [4.6, 4.8, 4.3],
            'Customer Rating': [4.7, 4.5, 4.9],
            'Vehicle Type': ['Standard', 'Premium', 'SUV'],
            'Payment Method': ['UPI', 'Credit Card', 'Cash']
        })
        st.dataframe(example_df, use_container_width=False)

        example_csv = example_df.to_csv(index=False)
        st.download_button(
            label="📥 Скачать пример файла",
            data=example_csv,
            file_name="example_rides.csv",
            mime="text/csv",
            type="secondary"
        )

def show_model_analysis_page(predictor):
    st.title("📈 Анализ модели предсказания стоимости")
    st.markdown("---")

    if not predictor.model_data:
        st.error("❌ Модель не найдена. Сначала запустите обучение командой: `python main.py train`")
        return

    st.markdown("""
    ### 🎯 Анализ производительности модели

    Подробная информация о работе модели предсказания стоимости поездок.
    """)

    metrics = predictor.model_data['metrics']

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📐 Test R²", f"{metrics['Test R2']:.4f}")
        st.markdown("*Коэффициент детерминации*")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🎯 Test MAE", f"${metrics['Test MAE']:.2f}")
        st.markdown("*Средняя абсолютная ошибка*")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📊 Test MSE", f"{metrics['Test MSE']:.2f}")
        st.markdown("*Среднеквадратичная ошибка*")
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        model_name = predictor.model_data['model_name'].replace('_', ' ').title()
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🤖 Тип модели", model_name)
        st.markdown("*Алгоритм предсказания*")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎯 Важность признаков")

    try:
        model = predictor.model_data['model']
        if hasattr(model, 'feature_importances_'):
            feature_importance = model.feature_importances_
            features = predictor.feature_names

            importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': feature_importance
            }).sort_values('Importance', ascending=False).head(15)

            fig, ax = plt.subplots(figsize=(10, 8))
            sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis', ax=ax)
            ax.set_title('Важность признаков в предсказании стоимости')
            ax.set_xlabel('Уровень важности')
            st.pyplot(fig)

            st.markdown("#### Топ-15 наиболее важных признаков:")
            st.dataframe(importance_df, use_container_width=True)

        else:
            st.info("⚠️ Для данной модели (Linear Regression) важность признаков не рассчитывается. Рекомендуется использовать Random Forest для анализа важности признаков.")

    except Exception as e:
        st.warning(f"Не удалось отобразить важность признаков: {str(e)}")

    st.markdown("---")
    st.markdown("### 📊 Статистика данных обучения")

    try:
        df = load_data()
        feature_info = get_feature_info()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("📈 Всего записей", len(df))
            st.markdown("*Объем тренировочных данных*")
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            valid_rows = df['Booking Value'].notnull().sum()
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("✅ Валидных записей", valid_rows)
            st.markdown("*После очистки данных*")
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Признаки", feature_info['n_features'])
            st.markdown("*Количество входных переменных*")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("#### 📊 Распределение стоимости поездок:")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(df['Booking Value'].dropna(), bins=50, ax=ax, color='#FF6B35')
        ax.set_xlabel('Стоимость поездки ($)')
        ax.set_ylabel('Количество поездок')
        ax.set_title('Распределение стоимости поездок в данных')
        ax.axvline(df['Booking Value'].mean(), color='red', linestyle='--', label=f'Среднее: ${df["Booking Value"].mean():.2f}')
        ax.legend()
        st.pyplot(fig)

    except Exception as e:
        st.warning(f"Не удалось загрузить статистику данных: {str(e)}")

if __name__ == "__main__":
    main()
