import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from algorithms.train_model import main as train_main
from algorithms.predict import RideBookingPredictor

def launch_web_app():
    """Запуск веб-приложения Streamlit"""
    print("\n" + "="*70)
    print("🌐 ЗАПУСК ВЕБ-ПРИЛОЖЕНИЯ NCR RIDE BOOKINGS PREDICTOR")
    print("="*70)

    try:
        import streamlit
        import subprocess

        web_app_path = os.path.join(os.path.dirname(__file__), 'web_app.py')
        if not os.path.exists(web_app_path):
            print("❌ Файл web_app.py не найден в корневой директории проекта")
            return

        print("🚀 Запуск Streamlit веб-приложения...")
        print("📱 Откройте браузер по адресу: http://localhost:8501")
        print("💡 Для остановки нажмите Ctrl+C")
        print("="*70 + "\n")

        subprocess.run([sys.executable, "-m", "streamlit", "run", web_app_path],
                      check=True)

    except ImportError:
        print("❌ Streamlit не установлен. Установите его командой:")
        print("   pip install streamlit")
    except KeyboardInterrupt:
        print("\n🔴 Приложение остановлено пользователем")
    except Exception as e:
        print(f"❌ Ошибка при запуске веб-приложения: {str(e)}")

def main():
    """Основная функция приложения NCR Ride Bookings ML"""
    parser = argparse.ArgumentParser(description="NCR Ride Bookings ML - Предсказание стоимости поездок")
    parser.add_argument('action', choices=['train', 'predict', 'web'], help='Действие: train, predict или web')
    parser.add_argument('--batch', help='Путь к CSV файлу для пакетного предсказания')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("🎯 NCR RIDE BOOKINGS MACHINE LEARNING SYSTEM 🎯")
    print("="*70)

    if args.action == 'train':
        print("🏋️ ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ")
        train_main()

    elif args.action == 'predict':
        print("🔮 ЗАПУСК ПРЕДСКАЗАНИЯ СТОИМОСТИ ПОЕЗДКИ")

        predictor = RideBookingPredictor()

        if predictor.model_data is None:
            print("❌ Модель не найдена. Сначала запустите обучение:")
            print("   python main.py train")
            return

        if args.batch:
            print(f"📊 Батчевое предсказание из файла: {args.batch}")
            predictor.predict_batch(args.batch)
        else:
            predictor.predict_interactive()

    elif args.action == 'web':
        launch_web_app()

    print("\n🎉 Операция завершена!\n")

if __name__ == "__main__":
    main()
