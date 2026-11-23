from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore


def initialize_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def initialize_vector_store(index, embeddings):

    vector_store = PineconeVectorStore(
        index=index, embedding=embeddings, namespace="portfolio"
    )

    return vector_store
