import faiss
import numpy as np
import pickle
import os

INDEX_PATH = "faiss.index"
CHUNKS_PATH = "chunks.pkl"


def create_faiss_index(embeddings, chunks):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, INDEX_PATH)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)


def search(question_embedding, k=3):

    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    distances, indices = index.search(
        np.array([question_embedding]).astype("float32"),
        k
    )

    results = []

    for idx in indices[0]:
        results.append(chunks[idx])

    return results