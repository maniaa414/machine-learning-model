import joblib
import pandas as pd
import numpy as np
import sys
import os

# Добавляем путь к datasets для импорта
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'datasets'))
from download_data import create_features, USEFUL_FEATURES

MODEL_PATH = "algorithms/ride_booking_model.joblib"

class RideBookingPredictor:
    """Класс для предсказания стоимости поездок с улучшенными признаками"""

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model_data = None
        self.feature_names = None
        self.load_model()

    def load_model(self):
        """Загрузка модели и обновление списка признаков"""
        try:
            self.model_data = joblib.load(self.model_path)
            self.feature_names = self.model_data.get('feature_names', USEFUL_FEATURES)
            print(f"✓ Модель загружена: {self.model_data.get('model_name', 'Unknown')}")
            print(f"✓ Используется {len(self.feature_names)} признаков для предсказания")
            return self.model_data['model']
        except FileNotFoundError:
            print(f"❌ Модель не найдена: {self.model_path}")
            return None

    def predict_booking_value(self, input_data):
        """Предсказание с применением feature engineering"""
        if self.model_data is None:
            return None

        try:
            # Создаем DataFrame из входных данных
            if isinstance(input_data, dict):
                df_input = pd.DataFrame([input_data])
            else:
                df_input = input_data

            # Берем только основные признаки и применяем feature engineering
            X = df_input[USEFUL_FEATURES].copy()
            X = create_features(X)  # Применяем те же преобразования что и при обучении

            # Убеждаемся, что признаки совпадают с теми, на которых обучалась модель
            X = X.reindex(columns=self.feature_names, fill_value=0)

            # Предсказание
            prediction = self.model_data['model'].predict(X)
            return prediction

        except Exception as e:
            print(f"❌ Ошибка при предсказании: {str(e)}")
            return None
    
    def predict_interactive(self):
        """Интерактивный ввод данных для предсказания"""
        if self.model_data is None:
            return
        
        print("\n" + "="*60)
        print("ИНТЕРАКТИВНОЕ ПРЕДСКАЗАНИЕ СТОИМОСТИ ПОЕЗДКИ")
        print("="*60)
        
        print("\n🎯 Признаки для предсказания:")
        print("Основные признаки:", ", ".join(USEFUL_FEATURES))
        print("Дополнительно создаются: distance_category, rating_diff, avg_rating, total_time, time_per_distance, driver_rating_category, customer_rating_category")
        
        # Пример входных данных
        example_data = {
            'Ride Distance': 20.0,
            'Driver Ratings': 4.5,
            'Customer Rating': 4.7,
            'Avg VTAT': 15.0,
            'Avg CTAT': 10.0
        }
        
        print("\nПример входных данных:")
        for key, value in example_data.items():
            print(f"  {key}: {value:.1f}")
        
        # Быстрое предсказание на примере
        print("\n" + "-"*40)
        prediction = self.predict_booking_value(example_data)
        if prediction is not None:
            print(f"🎉 Предсказанная стоимость (пример): ${prediction[0]:.2f}")
        print("-"*40)
        
        # Интерактивный ввод
        print("\n💡 Введите свои значения (или нажмите Enter для значений по умолчанию):")
        user_data = {}
        
        for feature in USEFUL_FEATURES:
            prompt = f"{feature} (по умолчанию {example_data.get(feature, '0.0')}): "
            value_str = input(prompt)
            
            if value_str.strip() == "":
                user_data[feature] = example_data.get(feature, 0.0)
            else:
                try:
                    user_data[feature] = float(value_str)
                except ValueError:
                    print(f"❌ Ошибка: '{value_str}' не является числом")
                    return
        
        # Предсказание
        prediction = self.predict_booking_value(user_data)
        
        if prediction is not None:
            print("\n" + "="*40)
            print(f"💰 ПРЕДСКАЗАННАЯ СТОИМОСТЬ ПОЕЗДКИ: ${prediction[0]:.2f}")
            print("="*40)
            
            # Интерпретация
            print("💡 Интерпретация:")
            if prediction[0] > 100:
                print("  - Высокая стоимость - возможно, дальняя поездка или премиум-транспорт")
            elif prediction[0] > 50:
                print("  - Средняя стоимость - обычная поездка")
            else:
                print("  - Низкая стоимость - короткая поездка или эконом-класс")
        else:
            print("❌ Не удалось выполнить предсказание")

def main():
    """Основная функция для предсказаний"""
    print("\n" + "="*60)
    print("NCR RIDE BOOKINGS - ПРЕДСКАЗАНИЕ СТОИМОСТИ ПОЕЗДКИ")
    print("="*60)
    
    predictor = RideBookingPredictor()
    
    if predictor.model_data is None:
        return
    
    # Интерактивный режим
    predictor.predict_interactive()

if __name__ == "__main__":
    main()
