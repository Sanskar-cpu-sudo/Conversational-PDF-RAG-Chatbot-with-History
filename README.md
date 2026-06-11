# Conversational PDF RAG Chatbot

A Streamlit-based Conversational Retrieval-Augmented Generation (RAG) application that allows users to upload multiple PDF documents and chat with their contents. The application uses LangChain, ChromaDB, Hugging Face Embeddings, and Groq LLMs to provide accurate, context-aware responses while maintaining conversation history.

## Features

* Upload multiple PDF documents
* Extract and process PDF content
* Create vector embeddings using Hugging Face models
* Store embeddings in ChromaDB
* Context-aware retrieval using LangChain
* Conversational chat history support
* Groq LLM integration
* User-specific chat sessions
* Simple Streamlit interface

## Tech Stack

* Python
* Streamlit
* LangChain
* ChromaDB
* Hugging Face Embeddings
* Groq LLM
* PyPDF
* dotenv

## Project Structure

```
project/
│
├── app.py
├── .env
├── requirements.txt
├── README.md
└── temp.pdf
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/pdf-conversational-rag-chatbot.git
cd pdf-conversational-rag-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file:

```env
HF_TOKEN=your_huggingface_token
```

## Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

The application will open in your browser.

## Usage

1. Enter your Groq API Key.
2. Provide a Session ID.
3. Upload one or more PDF files.
4. Ask questions related to the uploaded documents.
5. View responses generated using the document context and conversation history.

## How It Works

### Document Processing

* PDFs are uploaded and loaded using PyPDFLoader.
* Documents are split into chunks using RecursiveCharacterTextSplitter.

### Embedding Generation

* Hugging Face model:

  * all-MiniLM-L6-v2
* Text chunks are converted into vector embeddings.

### Vector Database

* ChromaDB stores document embeddings.
* Relevant chunks are retrieved using similarity search.

### Conversational RAG

* Previous chat history is maintained.
* User questions are rewritten into standalone queries.
* Retrieved document context is passed to the LLM.
* Groq's Llama 3.3 70B model generates answers.

## Dependencies

* streamlit
* langchain
* langchain-community
* langchain-core
* langchain-chroma
* langchain-groq
* langchain-huggingface
* chromadb
* sentence-transformers
* pypdf
* python-dotenv

## Future Improvements

* Persistent vector database
* Source citations
* PDF preview
* User authentication
* Cloud deployment
* Support for DOCX and TXT files

## License

This project is licensed under the MIT License.

## Author

Developed using LangChain, Groq, ChromaDB, and Streamlit.
