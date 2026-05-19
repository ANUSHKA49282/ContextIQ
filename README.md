# ContextIQ - Context-Aware Document Q&A Bot

## Overview

ContextIQ is a context-aware Document Question Answering chatbot developed using Retrieval-Augmented Generation (RAG). The application allows users to upload PDF documents and ask questions based only on the uploaded content. The chatbot retrieves relevant document sections using semantic similarity search and generates accurate responses using a Large Language Model.

## Features

* PDF document upload
* Chat-based question answering interface
* Retrieval-Augmented Generation (RAG) pipeline
* Semantic similarity search using FAISS
* Source reference display
* Confidence score generation
* Session-based chat history
* Out-of-scope question handling

## Tech Stack

The project was developed using Python and Streamlit for the frontend interface. LangChain was used for implementing the RAG pipeline, while Sentence Transformers generated embeddings for semantic search. FAISS was used as the vector database for similarity-based retrieval. PyPDF handled PDF text extraction, and the Groq API with the Llama 3.1 8B Instant model was used for generating responses.

## Working Process

1. Upload a PDF document
2. Extract text from the document
3. Split text into smaller chunks
4. Generate embeddings for each chunk
5. Store embeddings in FAISS vector database
6. Retrieve relevant chunks based on user query
7. Generate responses using the LLM

## Chunking and Retrieval Strategy

The application uses RecursiveCharacterTextSplitter for dividing the document into smaller overlapping chunks. This improves retrieval accuracy by preserving contextual continuity between chunks. Sentence Transformers generate embeddings for semantic understanding, and FAISS performs similarity-based retrieval to identify the most relevant content for answering user questions.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```bash
ContextIQ/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## API Configuration

Create a `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_api_key_here
```

## Future Improvements

* Multi-document support
* Highlighting exact source paragraphs
* Export chat history
* Support for text files
* Improved UI design
* Advanced retrieval optimization
