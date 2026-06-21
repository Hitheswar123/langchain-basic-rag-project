from langchain_text_splitters import CharacterTextSplitter

def document_chunking(document,encoder:str, chunksize:int):
    text_splitter= CharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoder, chunk_size=chunksize, chunk_overlap=0
    )
    return text_splitter.split_documents(document)
