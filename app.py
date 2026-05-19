import streamlit as st
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import numpy as np
import faiss
import os

# Load Environment Variables

load_dotenv()

# Groq Client

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# Embedding Model

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# Page Configuration

st.set_page_config(
    page_title="ContextIQ",
    layout="wide"
)

# Title

st.title("ContextIQ - Document Q&A Bot")

st.write(
    "Upload a PDF and ask questions based only on the uploaded document."
)

# Session State

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar

with st.sidebar:

    st.header("Features")

    st.write("PDF Upload")
    st.write("Semantic Search")
    st.write("RAG Pipeline")
    st.write("Source References")
    st.write("Confidence Score")
    st.write("Chat History")

# File Upload

uploaded_file = st.file_uploader(
    "Upload PDF File",
    type=["pdf"]
)

# Process PDF

if uploaded_file:

    st.success("PDF uploaded successfully")

    pdf_reader = PdfReader(uploaded_file)

    full_text = ""

    for page in pdf_reader.pages:

        text = page.extract_text()

        if text:
            full_text += text

    # Text Chunking

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    chunks = splitter.split_text(full_text)

    # Create Embeddings

    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(embeddings)

    # Create FAISS Index

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    st.info(f"Document split into {len(chunks)} chunks")

    # Display Chat History

    for role, message in st.session_state.chat_history:

        with st.chat_message(role):

            st.write(message)

    # User Question

    question = st.chat_input(
        "Ask a question about the document"
    )

    if question:

        st.session_state.chat_history.append(
            ("user", question)
        )

        with st.chat_message("user"):

            st.write(question)

        # Question Embedding

        question_embedding = embedding_model.encode(
            [question]
        )

        question_embedding = np.array(question_embedding)

        # Similarity Search

        distances, indices = index.search(
            question_embedding,
            k=3
        )

        retrieved_chunks = []

        for i in indices[0]:

            retrieved_chunks.append(chunks[i])

        context = "\n\n".join(retrieved_chunks)

        # Confidence Score

        best_distance = distances[0][0]

        confidence = round(
            (1 / (1 + best_distance)) * 100,
            2
        )

        # Out of Scope Check

        if confidence < 35:

            answer = (
                "This question appears outside "
                "the uploaded document."
            )

            source_text = "No relevant source found."

        else:

            # Prompt

            prompt = f"""
You are a document assistant.

Answer ONLY using the provided context.

If the answer is not present in the context,
say:
"I could not find this information in the uploaded document."

Context:
{context}

Question:
{question}
"""

            # LLM Response

            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            answer = response.choices[0].message.content

            source_text = retrieved_chunks[0]

        # Save Bot Response

        st.session_state.chat_history.append(
            ("assistant", answer)
        )

        # Display Bot Response

        with st.chat_message("assistant"):

            st.write(answer)

            st.subheader("Source Reference")

            st.info(source_text[:500])

            st.subheader("Confidence Score")

            st.progress(min(int(confidence), 100))

            st.write(f"{confidence}%")