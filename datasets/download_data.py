import pandas as pd
import numpy as np
import os

# Максимально упростим
DATA_PATH = "ncr_ride_bookings.csv"
TARGET_COLUMN = 'Booking Value'
USEFUL_FEATURES = ['Ride Distance', 'Driver Ratings', 'Customer Rating', 'Avg VTAT', 'Avg CTAT']

def load_data():
    """Загрузка данных"""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Файл данных не найден: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)

def preprocess_data(df):
    """Максимально простая предобработка"""
    print("Простая предобработка данных...")

    # Создаем копию данных
    df = df.copy()

    # Удаляем строки с пустым целевым значением
    df = df.dropna(subset=[TARGET_COLUMN])
    print(f"После очистки: {len(df)} записей")

    # Разделяем на признаки и целевую переменную
    y = df[TARGET_COLUMN]

    # Используем только основные числовые признаки
    X = df[USEFUL_FEATURES].copy()

    # Заполняем NaN средними значениями
    X = X.fillna(X.mean())
    y = y.fillna(y.mean())

    print(f"Признаки: {list(X.columns)}")
    print(f"Диапазон стоимости: ${y.min():.0f} - ${y.max():.0f}")

    return X, y

def create_features(X):
    """Создание дополнительных признаков для модели"""
    X = X.copy()
    
    # Базовые признаки уже есть
    if 'Ride Distance' in X.columns:
        # Категория расстояния
        X['distance_category'] = pd.cut(X['Ride Distance'], 
                                       bins=[0, 10, 25, 50, float('inf')], 
                                       labels=['short', 'medium', 'long', 'very_long'])
        X['distance_category'] = X['distance_category'].astype(str)
    
    if 'Driver Ratings' in X.columns and 'Customer Rating' in X.columns:
        # Разница рейтингов
        X['rating_diff'] = X['Driver Ratings'] - X['Customer Rating']
        # Средний рейтинг
        X['avg_rating'] = (X['Driver Ratings'] + X['Customer Rating']) / 2
    
    if 'Avg VTAT' in X.columns and 'Avg CTAT' in X.columns:
        # Общее время
        X['total_time'] = X['Avg VTAT'] + X['Avg CTAT']
        # Время на единицу расстояния
        if 'Ride Distance' in X.columns:
            X['time_per_distance'] = X['total_time'] / (X['Ride Distance'] + 1e-8)  # избегаем деления на 0
    
    if 'Driver Ratings' in X.columns:
        # Категория рейтинга водителя
        X['driver_rating_category'] = pd.cut(X['Driver Ratings'], 
                                            bins=[0, 3.0, 4.0, 4.5, 5.0], 
                                            labels=['low', 'medium', 'high', 'excellent'])
        X['driver_rating_category'] = X['driver_rating_category'].astype(str)
    
    if 'Customer Rating' in X.columns:
        # Категория рейтинга клиента
        X['customer_rating_category'] = pd.cut(X['Customer Rating'], 
                                              bins=[0, 3.0, 4.0, 4.5, 5.0], 
                                              labels=['low', 'medium', 'high', 'excellent'])
        X['customer_rating_category'] = X['customer_rating_category'].astype(str)
    
    return X

def get_feature_info():
    """Получение информации о признаках"""
    df = load_data()
    X, y = preprocess_data(df)
    
    return {
        'feature_names': list(X.columns),
        'n_features': X.shape[1],
        'target_name': TARGET_COLUMN,
        'target_range': (y.min(), y.max())
    }

if __name__ == "__main__":
    df = load_data()
    X, y = preprocess_data(df)
    print("\n" + "="*50)
    print("Примеры данных:")
    print(X.head())
    print(f"\nПримеры целевой переменной:\n{y.head()}")
