# RAG-pipeline

RAG-ассистент для системного анализа и работы с требованиями.  
Streamlit UI + Chroma (векторная база) + Vertex AI (Gemini).

## Возможности

- Ответы на вопросы по вашим документам (PDF, DOCX, TXT, MD)
- Контекст из базы знаний + история диалога
- Сохранение диалогов в отдельное векторное хранилище
- Переключение поиска по базе знаний в интерфейсе

## Требования

- Python 3.10+
- Google Cloud проект с включённым **Vertex AI API**
- JSON-ключ сервисного аккаунта с доступом к Vertex AI

## Быстрый старт

### 1. Клонирование и окружение

```powershell
git clone https://github.com/DimaDiner/RAG-pipeline.git
cd RAG-pipeline
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Настройка переменных окружения

```powershell
copy .env.example .env
```

Заполните `.env`:

| Переменная | Описание |
|---|---|
| `GCP_PROJECT_ID` | ID проекта Google Cloud |
| `SERVICE_ACCOUNT_KEY_PATH` | Путь к JSON-ключу сервисного аккаунта |
| `DATA_PATH` | Папка с документами для индексации |
| `VECTORSTORE_PATH` | Путь к базе знаний Chroma |
| `DIALOGUE_VECTORSTORE_PATH` | Путь к хранилищу диалогов |
| `EMBEDDING_MODEL_NAME` | Модель эмбеддингов Vertex AI |
| `LLM_MODEL_NAME` | Модель генерации (Gemini) |

Положите ключ сервисного аккаунта, например, в `credentials/service-account.json` (папка `credentials/` игнорируется git).

### 3. Запуск приложения (готовая база знаний)

В репозитории уже включены предварительно проиндексированные хранилища:

- `chroma_db_store/` — база знаний (коллекция `langchain`)
- `dialogue_chroma_store/` — история диалогов (коллекция `dialogue`)

После настройки `.env` можно сразу запускать приложение — переиндексация не обязательна.

```powershell
streamlit run app.py
```

### 4. (Опционально) Свои документы и переиндексация

Положите файлы в отдельную папку и укажите путь в `DATA_PATH`.  
Поддерживаемые форматы: `.pdf`, `.docx`, `.doc`, `.txt`, `.md`.

```powershell
python 1_index_data.py
```

> **Внимание:** скрипт индексации удаляет и пересоздаёт `chroma_db_store/`.  
> Не запускайте его, если хотите сохранить текущую базу знаний из репозитория.

## Структура проекта

```
RAG-pipeline/
├── app.py                  # Streamlit-приложение
├── 1_index_data.py         # Индексация документов в Chroma
├── requirements.txt
├── .env.example            # Шаблон конфигурации
├── AI_Context_Data/
│   └── example/            # Папка для своих документов (см. README внутри)
├── chroma_db_store/        # База знаний Chroma (включена в репозиторий)
└── dialogue_chroma_store/  # История диалогов Chroma (включена в репозиторий)
```

## Безопасность

- Не коммитьте `.env`, JSON-ключи сервисного аккаунта и исходные рабочие документы
- Папка `credentials/` и файлы `*.json` с ключами GCP добавлены в `.gitignore`
- Локальные данные в `AI_Context_Data/` (кроме `example/`) не попадают в репозиторий
- В репозиторий включены только векторные хранилища (`chroma_db_store/`, `dialogue_chroma_store/`), а не исходные тексты документов

## Лицензия

MIT — см. [LICENSE](LICENSE).

## Автор

[DimaDiner](https://github.com/DimaDiner)
