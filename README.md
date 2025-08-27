# Assistant-SA (LERA)

Краткое описание:
LERA — RAG ассистент для системного анализа и требований. Streamlit UI + Chroma векторная база + Vertex AI (Gemini) для ответов.

Быстрый старт:
1. Скопируйте `.env.example` в `.env` и заполните значения (не храните реальные ключи в репозитории).
2. Создайте виртуальное окружение и установите зависимости:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Индексируйте документы (если ещё не сделали):
```powershell
python 1_index_data.py
```

4. Запустите приложение:
```powershell
streamlit run app.py
```

Переменные окружения (см. `.env.example`):
- SERVICE_ACCOUNT_KEY_PATH — путь к JSON ключу сервисного аккаунта GCP
- GCP_PROJECT_ID — ID проекта GCP
- VECTORSTORE_PATH, DIALOGUE_VECTORSTORE_PATH — каталоги хранилищ Chroma
- EMBEDDING_MODEL_NAME, LLM_MODEL_NAME — модели Vertex AI

Безопасность:
- Никогда не коммитьте JSON ключи или `.env` с реальными секретами.

Контакты:
- Автор: DimaDiner
