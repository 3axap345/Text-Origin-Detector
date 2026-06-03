---
title: AI Text Detector
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
---

# AI Text Detector

Приложение на Streamlit для определения происхождения текста: человек или ИИ.

## Структура проекта

```text
project/
├─ src/
│  ├─ app.py              # Streamlit-приложение
│  └─ train.py            # дообучение модели
├─ models/
│  ├─ base/               # исходная модель
│  └─ improved/           # дообученная модель и calibration.json
├─ scripts/
│  ├─ run_app.bat         # запуск приложения
│  ├─ train_model.bat     # обучение на GPU
│  └─ train_model_cpu.bat # обучение на CPU
├─ logs/                  # служебные логи
├─ run_app.bat            # быстрый запуск приложения
├─ train_model.bat        # быстрый запуск обучения на GPU
└─ train_model_cpu.bat    # быстрый запуск обучения на CPU
```

## Запуск приложения

Двойной клик по:

```text
run_app.bat
```

Или из PowerShell:

```powershell
.\run_app.bat
```

После запуска открыть:

```text
http://localhost:8501
```

Окно с Streamlit нужно оставить открытым.

## Виртуальное окружение

Проект использует локальное окружение:

```text
.venv
```

Все `.bat`-файлы уже запускают Python из `.venv`, поэтому отдельно активировать окружение для обычного запуска не нужно.

Если окружение нужно создать заново:

```powershell
cd "C:\Users\User\OneDrive\Рабочий стол\project"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Проверка GPU:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Обучение модели

Датасет ожидается здесь:

```text
C:\Users\User\Downloads\dataset.xlsx
```

Формат датасета:

```text
Text   - текст
Label  - 0 для ИИ, 1 для человека
```

GPU-обучение:

```powershell
.\train_model.bat
```

CPU-обучение:

```powershell
.\train_model_cpu.bat
```

Результат сохраняется в:

```text
models/improved
```

Приложение автоматически использует `models/improved`, если эта папка существует. Иначе берёт `models/base`.

## Проверка качества

После обучения `train.py` печатает:

- выбранный порог `Human threshold`;
- `Validation report`;
- `Test report`;
- confusion matrix.

Порог сохраняется в:

```text
models/improved/calibration.json
```
