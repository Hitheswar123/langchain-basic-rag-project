from langchain_qdrant import QdrantVectorStore
from constants import COLLECTION_NAME


def indexing_to_qdrant(documents, embedder):
    vectorstore = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=embedder,
    path="./qdrant_data",
    collection_name=COLLECTION_NAME,
    )
    return vectorstore

def retriving_from_qdrant(vectorstore, top_k):
    return vectorstore.as_retriever(search_kwargs={"k": top_k})