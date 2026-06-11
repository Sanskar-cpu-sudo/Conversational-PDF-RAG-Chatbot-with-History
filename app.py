import streamlit as st
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_community.chat_message_histories import (
    ChatMessageHistory
)

from langchain_core.chat_history import (
    BaseChatMessageHistory
)

from langchain_core.runnables.history import (
    RunnableWithMessageHistory
)

# =====================================================
# LOAD ENV
# =====================================================

load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# =====================================================
# STREAMLIT UI
# =====================================================

st.title(
    "Conversational RAG With PDF Uploads And Chat History"
)

st.write(
    "Upload PDFs and chat with their content"
)

api_key = st.text_input(
    "Enter your Groq API Key:",
    type="password"
)

# =====================================================
# MAIN APP
# =====================================================

if api_key:

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile"
    )

    session_id = st.text_input(
        "Session ID",
        value="default_session"
    )

    if "store" not in st.session_state:
        st.session_state.store = {}

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:

        # =================================================
        # LOAD PDFs
        # =================================================

        documents = []

        for uploaded_file in uploaded_files:

            temp_pdf = "./temp.pdf"

            with open(temp_pdf, "wb") as file:
                file.write(uploaded_file.getvalue())

            loader = PyPDFLoader(temp_pdf)

            docs = loader.load()

            documents.extend(docs)

        # =================================================
        # CHUNKING
        # =================================================

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=5000,
            chunk_overlap=500
        )

        splits = text_splitter.split_documents(
            documents
        )

        # =================================================
        # VECTOR STORE
        # =================================================

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings
        )

        retriever = vectorstore.as_retriever()

        # =================================================
        # QUESTION REWRITING PROMPT
        # =================================================

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question. "
            "Only rewrite the question if needed."
        )

        contextualize_q_prompt = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        contextualize_q_system_prompt
                    ),
                    MessagesPlaceholder(
                        "chat_history"
                    ),
                    (
                        "human",
                        "{input}"
                    ),
                ]
            )
        )

        # =================================================
        # HISTORY AWARE RETRIEVER (LCEL)
        # =================================================

        history_aware_retriever = (
            contextualize_q_prompt
            | llm
            | StrOutputParser()
            | retriever
        )

        # =================================================
        # QA PROMPT
        # =================================================

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following retrieved context to answer "
            "the question. If you don't know the answer, "
            "say you don't know. "
            "Use three sentences maximum.\n\n"
            "{context}"
        )

        qa_prompt = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        system_prompt
                    ),
                    MessagesPlaceholder(
                        "chat_history"
                    ),
                    (
                        "human",
                        "{input}"
                    ),
                ]
            )
        )

        # =================================================
        # CONVERSATIONAL RAG CHAIN
        # =================================================

        conversational_rag = (
            RunnablePassthrough.assign(
                context=history_aware_retriever
            )
            | qa_prompt
            | llm
        )

        # =================================================
        # MEMORY FUNCTION
        # =================================================

        def get_session_history(
            session: str
        ) -> BaseChatMessageHistory:

            if (session not in st.session_state.store
            ):
                st.session_state.store[
                    session
                ] = ChatMessageHistory()

            return st.session_state.store[
                session
            ]

        # =================================================
        # ADD CHAT MEMORY
        # =================================================

        conversational_rag_chain = (
            RunnableWithMessageHistory(
                conversational_rag,
                get_session_history,
                input_messages_key="input",
                history_messages_key="chat_history",
            )
        )

        # =================================================
        # USER INPUT
        # =================================================

        user_input = st.text_input(
            "Your Question:"
        )

        if user_input:

            session_history = (
                get_session_history(
                    session_id
                )
            )

            response = (
                conversational_rag_chain.invoke(
                    {
                        "input": user_input
                    },
                    config={
                        "configurable": {
                            "session_id":
                            session_id
                        }
                    }
                )
            )

            st.write(
                "Assistant:",
                response.content
            )

            st.write(
                "Chat History:",
                session_history.messages
            )

else:

    st.warning(
        "Please enter the Groq API Key"
    )
