# langchain-basic-rag-project
This Project is but a basic langchain RAG Application
- WebBaseLoader to load data
- Fixed Chunking with chuck size 100
- "all-MiniLM-L6-v2" Embedding Model using HuggingFace
- Langchain Qdrant for Vector DB
- Langchain Groq with "openai/gpt-oss-safeguard-20b" MODEL 


# Pre-requisites
- Setup the Groq API Keys:https://console.groq.com/keys
- Create the virtual env
- create .env file in root
- Add Groq API key in GROQ_API_KEY variable in .env file

# How to Run the script
- Clone the Repo in to local
- Install uv package in terminal using pip install uv
- Run uv sync
- Change the Query or make it run time using input query
- Run uv run src/rag.py