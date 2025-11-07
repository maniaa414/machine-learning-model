import sys
import subprocess
import os

def check_requirements():
    required_packages = [
        ('streamlit', 'streamlit'),
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('scikit-learn', 'sklearn'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn')
    ]
    missing_packages = []

    for name, import_name in required_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(name)

    if missing_packages:
        print("❌ Отсутствуют необходимые пакеты:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        print("\n💡 Установите зависимости командой:")
        print("   pip install -r requirements.txt")
        return False

    return True

def check_model():
    model_path = os.path.join(os.path.dirname(__file__), 'algorithms', 'ride_booking_model.joblib')
    if not os.path.exists(model_path):
        print("⚠️  Обученная модель не найдена!")
        print(f"   Путь: {model_path}")
        print("\n💡 Рекомендуется предварительно обучить модель:")
        print("   python main.py train")
        print("   (или продолжить без модели - некоторые функции будут недоступны)")
        input("\nНажмите Enter чтобы продолжить...")

def main():
    print("\n" + "="*60)
    print("🚗 NCR RIDE BOOKINGS PRICE PREDICTION WEB APP 🚗")
    print("="*60)

    if not check_requirements():
        sys.exit(1)

    check_model()

    print("\n🌐 Запуск веб-диагностики...")
    print("📁 Рабочая директория:", os.getcwd())
    print("🐍 Python версия:", sys.version.split()[0])
    print("📦 Основные пакеты: OK")

    try:
        web_app_path = os.path.join(os.path.dirname(__file__), 'web_app.py')
        if not os.path.exists(web_app_path):
            print(f"❌ Файл web_app.py не найден: {web_app_path}")
            sys.exit(1)

        print("\n🍀 Запуск веб-приложения...")
        print("📱 Через несколько секунд откройте в браузере:")
        print("   http://localhost:8501")
        print("\n" + "="*60)
        print("💡 Для остановки нажмите Ctrl+C в терминале")
        print("="*60 + "\n")

        subprocess.run([sys.executable, "-m", "streamlit", "run", web_app_path], check=True)

    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка при запуске Streamlit: {e}")
        print("💡 Попробуйте запустить вручную:")
        print("   streamlit run web_app.py")
    except KeyboardInterrupt:
        print("\n\n🛑 Приложение остановлено пользователем")
        print("👋 Спасибо за использование NCR Ride Bookings Predictor!")
    except Exception as e:
        print(f"❌ Неожиданная ошибка: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
