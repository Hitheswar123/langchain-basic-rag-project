from langchain_huggingface import HuggingFaceEmbeddings
from constants import EMBED_MODEL, SOURCE_URL, CHUNKING_MODEL, CHUNK_SIZE, TOP_K, GROQ_MODEL
from ingestion import load_document, format_docs
from chunking import document_chunking
from indexing import indexing_to_qdrant, retriving_from_qdrant
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
load_dotenv()



def langchain_rag(query:str):
    """
    End-to-end Langchain RAG pipeline:
      1. Retrieve relevant chunks from Qdrant
      2. Format them as a context block
      3. Send context + query to Groq and return the answer
    """
    # Load and chunk the document
    document= load_document(SOURCE_URL)
    print("..............................Document loaded. Chunking into pieces..................................")
    document_chunks= document_chunking(document, CHUNKING_MODEL, CHUNK_SIZE)
    print(f"........................{len(document_chunks)} chunk texts are created.........................................")

    # Embedding 
    embedder= HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    print(f"......................... embedding are successful.....................................................")

    # Indexing to Qdrant
    vectorstore= indexing_to_qdrant(document_chunks,embedder)
    print("...............................Indexing is successful...................................................")
    
    # Retrive Data from Qdrant
    retriver= retriving_from_qdrant(vectorstore)
    print("............................. Retrival is successful...................................................")

    # Chat Prompt
    RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer using ONLY the context below. Cite section names. Say 'I don't know' if unsure."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])

    # LLM
    llm = ChatGroq(
        api_key= os.getenv("GROQ_API_KEY"),
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
      )

    
    query_documents= retriver.invoke(query)
    context= format_docs(query_documents)
    user_prompt= RAG_PROMPT.invoke({"context": context, "question": query})
    print("................................... Starting LLM..........................................................")
    response= llm.invoke(user_prompt)
    return response.content

if __name__ == "__main__":
    # Example query
    #query = "How many casual leaves am I entitled to?""
    query = input("Please enter your Query:")
    answer, context = langchain_rag(query)
    print(f"\nQuestion: {query}\nAnswer: {answer}\n")
    print(f"{250*'='}")





