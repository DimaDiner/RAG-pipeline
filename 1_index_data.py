import os
import logging
import traceback
from pathlib import Path
from google.oauth2 import service_account # <--- ДОБАВЛЕН ИМПОРТ

# Импорты Langchain
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import Chroma

# Настройка базового логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Настройки ---
# Путь к папке с вашими документами
DATA_PATH = "D:/assistant/AI_Context_Data"
# Путь, где будет сохранена векторная база данных
VECTORSTORE_PATH = "./chroma_db_store"
# Имя модели эмбеддингов Google (можно вернуть @003 или оставить @001 для теста)
EMBEDDING_MODEL_NAME = "text-multilingual-embedding-002"
# Настройки разбиения текста
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 250

# ID вашего Google Cloud проекта
GCP_PROJECT_ID = "system-analyst"
# Путь к файлу ключа сервисного аккаунта
SERVICE_ACCOUNT_KEY_PATH = 'D:/assistant/system-analyst-1a14e5c0b751.json' # <--- УБЕДИСЬ, ЧТО ПУТЬ ВЕРНЫЙ

# --- Проверка наличия ключа (делаем ДО попытки использования) ---
if not SERVICE_ACCOUNT_KEY_PATH or not os.path.exists(SERVICE_ACCOUNT_KEY_PATH):
    logging.error(f"Ошибка: Файл ключа сервисного аккаунта не указан или не найден по пути: {SERVICE_ACCOUNT_KEY_PATH}")
    logging.error("Пожалуйста, укажите правильный путь в SERVICE_ACCOUNT_KEY_PATH и убедитесь, что файл существует.")
    exit()
else:
    logging.info(f"Будет использоваться ключ сервисного аккаунта: {SERVICE_ACCOUNT_KEY_PATH}")


# --- Проверка папки с данными ---
if not os.path.exists(DATA_PATH) or not os.path.isdir(DATA_PATH):
    logging.error(f"Ошибка: Папка с данными не найдена или не является папкой по пути: {DATA_PATH}")
    logging.error("Пожалуйста, проверьте путь в переменной DATA_PATH.")
    exit()

# --- 1. Загрузка документов ---
logging.info(f"Поиск и загрузка документов из: {DATA_PATH}")

# Словарик для сопоставления расширений и загрузчиков
LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}

documents = []
error_files = []
data_path_obj = Path(DATA_PATH)
found_files_count = 0

for file_path in data_path_obj.rglob("*"):
    if file_path.is_file():
        found_files_count += 1
        file_ext = file_path.suffix.lower()
        if file_ext in LOADER_MAPPING:
            loader_class = LOADER_MAPPING[file_ext]
            logging.info(f"Обработка файла: {file_path} с помощью {loader_class.__name__}")
            try:
                if loader_class == TextLoader:
                    loader = loader_class(str(file_path), encoding='utf-8')
                else:
                    loader = loader_class(str(file_path))

                loaded_docs = loader.load()

                if loaded_docs:
                    for doc in loaded_docs:
                        doc.metadata = doc.metadata or {}
                        try:
                            doc.metadata['source'] = str(file_path.relative_to(data_path_obj))
                        except ValueError:
                            doc.metadata['source'] = str(file_path)
                        doc.metadata['filename'] = file_path.name

                    documents.extend(loaded_docs)
                    logging.debug(f"Успешно загружено и добавлено {len(loaded_docs)} частей из {file_path.name}")
                else:
                     logging.warning(f"Загрузчик {loader_class.__name__} не вернул данных для файла: {file_path}")

            except Exception as e:
                logging.warning(f"Ошибка при загрузке или обработке файла {file_path}: {e}")
                logging.error(f"ПОЛНАЯ ОШИБКА для файла {file_path}:\n{traceback.format_exc()}")
                error_files.append(str(file_path))
        else:
            logging.debug(f"Пропуск файла с неподдерживаемым расширением: {file_path}")

# --- Проверка и вывод результата загрузки ---
if not found_files_count:
     logging.warning(f"В папке {DATA_PATH} не найдено вообще никаких файлов.")
     exit()
elif not documents and not error_files:
     logging.warning(f"В папке {DATA_PATH} не найдено файлов с поддерживаемыми расширениями ({', '.join(LOADER_MAPPING.keys())}).")
     exit()
elif not documents and error_files:
     logging.error(f"Не удалось успешно загрузить ни одного документа из найденных файлов.")
     exit()

if documents:
    logging.info(f"Успешно загружено всего документов/страниц: {len(documents)}.")
if error_files:
    logging.warning(f"Не удалось загрузить/обработать следующие файлы ({len(error_files)}):")
    for f in error_files:
        logging.warning(f"  - {f}")

# --- 2. Разбиение документов на чанки ---
logging.info("Разбиение документов на чанки...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " ", ""],
    length_function=len
)
try:
    docs_chunks = text_splitter.split_documents(documents)
    logging.info(f"Документы разбиты на {len(docs_chunks)} чанков.")
except Exception as e:
     logging.error(f"Ошибка при разбиении документов на чанки: {e}")
     logging.error(f"Детали: {traceback.format_exc()}")
     exit()


if not docs_chunks:
    logging.error("Не удалось разбить документы на чанки (результат - пустой список). Проверьте содержимое документов.")
    exit()

# --- 3. Создание эмбеддингов и векторной базы ---
logging.info(f"Инициализация модели эмбеддингов: {EMBEDDING_MODEL_NAME} в проекте {GCP_PROJECT_ID}")

# ---> НАЧАЛО ИЗМЕНЕННОГО БЛОКА АУТЕНТИФИКАЦИИ ДЛЯ EMBEDDINGS <---
try:
    # Создаем объект credentials явно из файла ключа
    gcp_credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_KEY_PATH)
    logging.info(f"Учетные данные из файла ключа {SERVICE_ACCOUNT_KEY_PATH} успешно загружены.")

    # Инициализируем модель эмбеддингов от Google, ПЕРЕДАВАЯ credentials
    embeddings = VertexAIEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        project=GCP_PROJECT_ID,
        credentials=gcp_credentials # <--- ЯВНО ПЕРЕДАЕМ УЧЕТНЫЕ ДАННЫЕ
    )
    # Небольшая проверка работы модели
    _ = embeddings.embed_query("проверка связи с моделью")
    logging.info("Модель эмбеддингов успешно инициализирована.")
except Exception as e:
    logging.error(f"Ошибка при инициализации или проверке модели эмбеддингов: {e}")
    logging.error(f"Детали: {traceback.format_exc()}")
    logging.error("Убедитесь, что API Vertex AI включен, проект указан верно, файл ключа {SERVICE_ACCOUNT_KEY_PATH} существует и корректен, и модель доступна.")
    exit()
# ---> КОНЕЦ ИЗМЕНЕННОГО БЛОКА АУТЕНТИФИКАЦИИ ДЛЯ EMBEDDINGS <---

# --- Создание и сохранение векторной базы ---
logging.info(f"Создание/обновление и сохранение векторной базы данных в: {VECTORSTORE_PATH}")
if os.path.exists(VECTORSTORE_PATH):
    logging.warning(f"Удаление существующей папки векторной базы: {VECTORSTORE_PATH}")
    import shutil
    try:
        shutil.rmtree(VECTORSTORE_PATH)
    except OSError as e:
        logging.error(f"Не удалось удалить старую базу данных: {e}. Пожалуйста, удалите папку вручную.")
        exit()

try:
    vectorstore = Chroma.from_documents(
        documents=docs_chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_PATH
    )
    vectorstore.persist()
    logging.info("Векторная база данных успешно создана и сохранена!")
except Exception as e:
    logging.error(f"Ошибка при создании/сохранении векторной базы данных: {e}")
    logging.error(f"Детали: {traceback.format_exc()}")
    logging.error("Проверьте права доступа на запись в директорию, где запускается скрипт, и ответ от API эмбеддингов.")
    exit()

print("-" * 50)
print("Процесс индексации данных успешно завершен.")
print(f"Векторная база данных сохранена в: {os.path.abspath(VECTORSTORE_PATH)}")
print("-" * 50)