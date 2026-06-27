# 📄 DocMind AI

DocMind AI is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask natural language questions about their contents.

## Features

- Upload PDF documents
- Extract text using PyPDF
- Split text into chunks
- Generate embeddings using Sentence Transformers
- Store embeddings in FAISS
- Retrieve relevant document chunks
- Generate answers using Google Gemini

## Tech Stack

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Google Gemini API

## Architecture

PDF → Text Extraction → Chunking → Embeddings → FAISS → Retrieval → Gemini → Answer