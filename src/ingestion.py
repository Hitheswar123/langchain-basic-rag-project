from langchain_community.document_loaders import WebBaseLoader

def load_document(url:str):
    loader = WebBaseLoader(url)
    return loader.load()

def format_docs(docs):
    parts = []
    for i, doc in enumerate(docs, 1):
        dl_meta  = doc.metadata.get("dl_meta", {})
        parts.append(f"[{i}]: \n{doc.page_content}")
    return "\n\n---\n\n".join(parts)
