import os
import streamlit as st

from sentence_transformers import SentenceTransformer

from utils.pdf_loader import extract_text
from utils.chunking import split_text
from utils.embeddings import create_embeddings
from utils.faiss_db import create_faiss_index, search
from utils.gemini import generate_answer

st.set_page_config(
    page_title="DocMind AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocMind AI")
st.write("Upload a PDF and ask questions about it.")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    os.makedirs("uploads", exist_ok=True)

    pdf_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("✅ PDF Uploaded Successfully")

    with st.spinner("Extracting text..."):

        text = extract_text(pdf_path)

    st.success("✅ Text Extracted")

    chunks = split_text(text)

    st.write(f"Total Chunks : {len(chunks)}")

    with st.spinner("Creating Embeddings..."):

        embeddings = create_embeddings(chunks)

    st.success("✅ Embeddings Created")

    with st.spinner("Creating FAISS Index..."):

        create_faiss_index(
            embeddings,
            chunks
        )

    st.success("✅ Vector Database Ready")

    question = st.text_input(
        "Ask a question about the PDF"
    )

    if question:

        with st.spinner("Searching..."):

            question_embedding = embedding_model.encode(
                question,
                convert_to_numpy=True
            )

            retrieved_chunks = search(
                question_embedding,
                k=3
            )

        context = "\n\n".join(
            retrieved_chunks
        )

        with st.spinner("Generating Answer..."):

            answer = generate_answer(
                question,
                context
            )

        st.subheader("💡 Answer")

        st.write(answer)

        with st.expander("📚 Retrieved Chunks"):

            for i, chunk in enumerate(retrieved_chunks, start=1):

                st.markdown(f"### Chunk {i}")

                st.write(chunk)