import os
import logging
import traceback
import shutil
from pathlib import Path

from dotenv import load_dotenv
from google.oauth2 import service_account
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import Chroma

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()

DATA_PATH = os.getenv("DATA_PATH", "./AI_Context_Data/example")
VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "./chroma_db_store")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-multilingual-embedding-002")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "250"))
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
SERVICE_ACCOUNT_KEY_PATH = os.getenv("SERVICE_ACCOUNT_KEY_PATH")

LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


def main():
    if not GCP_PROJECT_ID or not SERVICE_ACCOUNT_KEY_PATH:
        logging.error("Укажите GCP_PROJECT_ID и SERVICE_ACCOUNT_KEY_PATH в файле .env (см. .env.example).")
        return 1

    if not os.path.exists(SERVICE_ACCOUNT_KEY_PATH):
        logging.error(f"Файл ключа сервисного аккаунта не найден: {SERVICE_ACCOUNT_KEY_PATH}")
        return 1

    if not os.path.isdir(DATA_PATH):
        logging.error(f"Папка с данными не найдена: {DATA_PATH}")
        return 1

    logging.info(f"Поиск и загрузка документов из: {DATA_PATH}")

    documents = []
    error_files = []
    data_path_obj = Path(DATA_PATH)
    found_files_count = 0

    for file_path in data_path_obj.rglob("*"):
        if not file_path.is_file():
            continue
        found_files_count += 1
        file_ext = file_path.suffix.lower()
        if file_ext not in LOADER_MAPPING:
            logging.debug(f"Пропуск файла с неподдерживаемым расширением: {file_path}")
            continue

        loader_class = LOADER_MAPPING[file_ext]
        logging.info(f"Обработка файла: {file_path} с помощью {loader_class.__name__}")
        try:
            if loader_class == TextLoader:
                loader = loader_class(str(file_path), encoding='utf-8')
            else:
                loader = loader_class(str(file_path))

            loaded_docs = loader.load()
            if not loaded_docs:
                logging.warning(f"Загрузчик {loader_class.__name__} не вернул данных для файла: {file_path}")
                continue

            for doc in loaded_docs:
                doc.metadata = doc.metadata or {}
                try:
                    doc.metadata['source'] = str(file_path.relative_to(data_path_obj))
                except ValueError:
                    doc.metadata['source'] = str(file_path)
                doc.metadata['filename'] = file_path.name

            documents.extend(loaded_docs)
        except Exception as e:
            logging.warning(f"Ошибка при загрузке файла {file_path}: {e}")
            logging.error(f"ПОЛНАЯ ОШИБКА для файла {file_path}:\n{traceback.format_exc()}")
            error_files.append(str(file_path))

    if not found_files_count:
        logging.warning(f"В папке {DATA_PATH} не найдено файлов.")
        return 1
    if not documents:
        logging.error("Не удалось загрузить ни одного документа.")
        return 1

    logging.info(f"Успешно загружено документов/страниц: {len(documents)}.")
    if error_files:
        logging.warning(f"Не удалось обработать файлы ({len(error_files)}):")
        for f in error_files:
            logging.warning(f"  - {f}")

    logging.info("Разбиение документов на чанки...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    try:
        docs_chunks = text_splitter.split_documents(documents)
        logging.info(f"Документы разбиты на {len(docs_chunks)} чанков.")
    except Exception as e:
        logging.error(f"Ошибка при разбиении документов: {e}")
        logging.error(traceback.format_exc())
        return 1

    if not docs_chunks:
        logging.error("Не удалось разбить документы на чанки.")
        return 1

    logging.info(f"Инициализация модели эмбеддингов: {EMBEDDING_MODEL_NAME} в проекте {GCP_PROJECT_ID}")
    try:
        gcp_credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_KEY_PATH)
        embeddings = VertexAIEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            project=GCP_PROJECT_ID,
            credentials=gcp_credentials,
        )
        embeddings.embed_query("проверка связи с моделью")
        logging.info("Модель эмбеддингов успешно инициализирована.")
    except Exception as e:
        logging.error(f"Ошибка при инициализации модели эмбеддингов: {e}")
        logging.error(traceback.format_exc())
        return 1

    logging.info(f"Создание векторной базы в: {VECTORSTORE_PATH}")
    if os.path.exists(VECTORSTORE_PATH):
        logging.warning(f"Удаление существующей папки векторной базы: {VECTORSTORE_PATH}")
        try:
            shutil.rmtree(VECTORSTORE_PATH)
        except OSError as e:
            logging.error(f"Не удалось удалить старую базу данных: {e}")
            return 1

    try:
        vectorstore = Chroma.from_documents(
            documents=docs_chunks,
            embedding=embeddings,
            persist_directory=VECTORSTORE_PATH,
        )
        vectorstore.persist()
        logging.info("Векторная база данных успешно создана и сохранена!")
    except Exception as e:
        logging.error(f"Ошибка при создании векторной базы: {e}")
        logging.error(traceback.format_exc())
        return 1

    print("-" * 50)
    print("Процесс индексации данных успешно завершен.")
    print(f"Векторная база данных сохранена в: {os.path.abspath(VECTORSTORE_PATH)}")
    print("-" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
