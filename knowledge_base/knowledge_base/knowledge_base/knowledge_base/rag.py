
import os
import chromadb

from sentence_transformers import SentenceTransformer


# ------------------------------
# CONFIGURATION
# ------------------------------

KNOWLEDGE_DIR = "knowledge_base"

DB_DIR = "/tmp/mindmate_chroma"


# ------------------------------
# LOAD EMBEDDING MODEL
# ------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ------------------------------
# INITIALIZE CHROMADB
# ------------------------------

client = chromadb.PersistentClient(
    path=DB_DIR
)

collection = client.get_or_create_collection(
    name="mindmate_knowledge"
)


# ------------------------------
# SPLIT DOCUMENTS
# ------------------------------

def split_text(text, chunk_size=500, overlap=80):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ------------------------------
# BUILD KNOWLEDGE BASE
# ------------------------------

def build_database():

    if collection.count() > 0:
        return

    all_chunks = []
    all_ids = []
    all_metadata = []

    for filename in os.listdir(KNOWLEDGE_DIR):

        if filename.endswith(".txt"):

            filepath = os.path.join(
                KNOWLEDGE_DIR,
                filename
            )

            with open(
                filepath,
                "r",
                encoding="utf-8"
            ) as file:

                text = file.read()

            chunks = split_text(text)

            for index, chunk in enumerate(chunks):

                all_chunks.append(chunk)

                all_ids.append(
                    f"{filename}_{index}"
                )

                all_metadata.append({
                    "source": filename
                })

    if not all_chunks:
        return

    embeddings = embedding_model.encode(
        all_chunks,
        normalize_embeddings=True
    ).tolist()

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadata
    )


# ------------------------------
# RETRIEVE RELEVANT DOCUMENTS
# ------------------------------

def retrieve_context(query, top_k=3):

    if collection.count() == 0:
        build_database()

    if collection.count() == 0:
        return []

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(
            top_k,
            collection.count()
        )
    )

    documents = results.get("documents", [[]])[0]

    metadata = results.get("metadatas", [[]])[0]

    output = []

    for document, details in zip(documents, metadata):

        source = details.get("source", "Unknown")

        output.append({
            "content": document,
            "source": source
        })

    return output
