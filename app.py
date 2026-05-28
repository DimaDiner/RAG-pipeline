import os
from dotenv import load_dotenv
import streamlit as st
import logging
import time
from langchain.memory import ConversationBufferMemory
from langchain_google_vertexai import VertexAIEmbeddings, VertexAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from google.oauth2 import service_account
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document

# Минимальная настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Настройки
load_dotenv()  # load variables from .env if present

# Конфигурация из переменных окружения (см. .env.example)
VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "./chroma_db_store")
DIALOGUE_VECTORSTORE_PATH = os.getenv("DIALOGUE_VECTORSTORE_PATH", "./dialogue_chroma_store")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-multilingual-embedding-002")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gemini-2.5-pro")
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
SERVICE_ACCOUNT_KEY_PATH = os.getenv("SERVICE_ACCOUNT_KEY_PATH")

# Аутентификация
if not GCP_PROJECT_ID or not SERVICE_ACCOUNT_KEY_PATH:
    st.error("Укажите GCP_PROJECT_ID и SERVICE_ACCOUNT_KEY_PATH в файле .env (см. .env.example).")
    st.stop()
if not os.path.exists(SERVICE_ACCOUNT_KEY_PATH):
    st.error(f"Файл ключа не найден: {SERVICE_ACCOUNT_KEY_PATH}")
    st.stop()
gcp_credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_KEY_PATH)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_KEY_PATH

# Инициализация компонентов
def initialize_components():
    # Добавим отладку для проверки пути
    logging.info(f"Проверка пути к векторной базе: {VECTORSTORE_PATH}")
    if not os.path.exists(VECTORSTORE_PATH):
        logging.error(f"Папка {VECTORSTORE_PATH} не найдена.")
        st.error("Векторная база не найдена. Запустите 1_index_data.py для создания базы.")
        st.stop()

    embeddings = VertexAIEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        project=GCP_PROJECT_ID,
        credentials=gcp_credentials
    )
    embeddings.embed_query("проверка связи")  # Проверка связи

    doc_vectorstore = Chroma(
        persist_directory=VECTORSTORE_PATH,
        embedding_function=embeddings,
        collection_name="langchain"
    )
    dialogue_vectorstore = Chroma(
        persist_directory=DIALOGUE_VECTORSTORE_PATH,
        embedding_function=embeddings,
        collection_name="dialogue"
    )

    doc_retriever = doc_vectorstore.as_retriever(search_kwargs={'k': 6})
    dialogue_retriever = dialogue_vectorstore.as_retriever(search_kwargs={'k': 5})

    llm = VertexAI(
        model_name=LLM_MODEL_NAME,
        project=GCP_PROJECT_ID,
        credentials=gcp_credentials,
        temperature=0.6,
        max_output_tokens=10024
    )
    return doc_retriever, dialogue_retriever, llm, embeddings, dialogue_vectorstore

# Суммирование истории
def summarize_history(memory, llm, max_messages=10, max_tokens=4000):
    history = memory.load_memory_variables({})["chat_history"]
    if not history:
        return []
    
    total_tokens = sum(len(str(msg.content)) for msg in history)
    if len(history) > max_messages or total_tokens > max_tokens:
        prompt = f"""
        Summarize the following conversation, focusing on key decisions and recommendations for system analysis:
        {chr(10).join([msg.content for msg in history])}
        Keep the summary concise and relevant.
        """
        summary = llm.invoke(prompt)
        return [AIMessage(content=f"Summary of previous conversation: {summary}")]
    return history

# RAG-цепочка
def create_rag_chain(doc_retriever, dialogue_retriever, llm, embeddings, dialogue_vectorstore):
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    template = """
    Ты - ИИ-ассистент, senior-системный аналитик в сфере финтеха.
    Помогай в проектировании программного обеспечения, основываясь на контексте из документов и истории диалога.
    Если информации в документах и истории диалога недостаточно, используй общие знания: "В документах нет информации, но исходя из общих практик...".
    Если не можешь ответить: "Я не могу точно ответить на этот вопрос."
    В ответах ссылайся на конкретные сущности: таблицы БД, запросы API, модули, интерфейсы.
    Если это необходимо, то указывай потенциальные ошибки и предлагай улучшения.
    Если для реализации поставленной задачи тебе недостаточно данных, то задавай уточняющие вопросы. 

    ИСТОРИЯ ДИАЛОГА:
    {chat_history}

    КОНТЕКСТ ИЗ ДОКУМЕНТОВ:
    {context}

    ВОПРОС ПОЛЬЗОВАТЕЛЯ:
    {question}

    ОТВЕТ АССИСТЕНТА:
    """
    prompt = ChatPromptTemplate.from_messages([("system", template)])

    def format_docs(docs):
        if not docs:
            return "Нет доступных документов."
        return "\n\n".join(f"Источник: {doc.metadata.get('source', 'неизвестно')}\n{doc.page_content[:500]}" for doc in docs)

    def load_dialogue_history(input_dict):
        question = input_dict["question"]
        history = []
        docs = dialogue_retriever.invoke(question)
        for doc in docs:
            history.append(HumanMessage(content=doc.metadata["user_input"]))
            history.append(AIMessage(content=doc.metadata["assistant_response"]))
        history.extend(summarize_history(memory, llm))
        return history

    def load_document_context(input_dict):
        use_db_search = input_dict.get("use_db_search", True)  # Получаем значение из входных данных
        if not use_db_search:  # Пропускаем поиск, если чекбокс выключен
            return "Поиск в базе знаний отключён."
        question = input_dict["question"]
        docs = doc_retriever.invoke(question)
        return format_docs(docs)

    def save_to_dialogue_vectorstore(user_input, assistant_response):
        doc = Document(
            page_content=f"User: {user_input}\nLERA: {assistant_response}",
            metadata={
                "user_input": user_input,
                "assistant_response": assistant_response,
                "timestamp": str(int(time.time()))
            }
        )
        dialogue_vectorstore.add_documents([doc])

    context_retriever = RunnablePassthrough.assign(
        context=RunnableLambda(load_document_context)
    )
    setup_and_retrieval = RunnablePassthrough.assign(
        chat_history=RunnableLambda(load_dialogue_history),
        context=context_retriever
    )
    rag_chain = setup_and_retrieval | prompt | llm | StrOutputParser()

    return rag_chain, memory, save_to_dialogue_vectorstore

# Streamlit интерфейс
st.title("Ассистент Системного Аналитика")
st.markdown(f"Модель: {LLM_MODEL_NAME} | Память: Включена | Знания: Контекст + Общие")

# Инициализация use_db_search
if 'use_db_search' not in st.session_state:
    st.session_state.use_db_search = True  # По умолчанию включён

# Проверка существования векторной базы перед инициализацией
if not os.path.exists(VECTORSTORE_PATH):
    st.error("Векторная база не найдена. Запустите 1_index_data.py для создания базы.")
    st.stop()

# Инициализация компонентов
if 'rag_chain' not in st.session_state:
    doc_retriever, dialogue_retriever, llm, embeddings, dialogue_vectorstore = initialize_components()
    st.session_state.rag_chain, st.session_state.memory, st.session_state.save_to_dialogue_vectorstore = create_rag_chain(
        doc_retriever, dialogue_retriever, llm, embeddings, dialogue_vectorstore
    )
    st.session_state.chat_history = []

# Чекбокс для включения/выключения поиска в базе знаний
use_db_search = st.checkbox("Поиск в базе знаний", value=st.session_state.use_db_search)
st.session_state.use_db_search = use_db_search

# Контейнер для истории чата
chat_container = st.container()

# Форма для ввода вопроса
with st.form(key='input_form', clear_on_submit=True):
    user_input = st.text_area("Ваш вопрос:", placeholder="Введите вопрос")
    submit_button = st.form_submit_button("Отправить")
    clear_button = st.form_submit_button("Очистить историю")

# Обработка очистки истории
if clear_button:
    st.session_state.chat_history = []
    st.session_state.memory.clear()

# Обработка вопроса
if submit_button and user_input:
    response = st.session_state.rag_chain.invoke({"question": user_input, "use_db_search": use_db_search})
    st.session_state.memory.save_context({"input": user_input}, {"output": response})
    st.session_state.chat_history.append({"user": user_input, "assistant": response})
    st.session_state.save_to_dialogue_vectorstore(user_input, response)

# Отображение истории чата
with chat_container:
    for chat in st.session_state.chat_history:
        st.markdown(f"**Вы:** {chat['user']}")
        st.markdown(f"**Ассистент:** {chat['assistant']}")
        st.markdown("---")