# simple_rag.py
# Minimal RAG example using LangChain + FAISS + OpenAI

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains.retrieval_qa.base import RetrievalQA
from dotenv import load_dotenv

load_dotenv()  # .env file load ஆகும்

api_key = os.getenv("OPENAI_API_KEY")
print(api_key)  # test மட்டும்





# 📄 STEP 2 — Load document
loader = TextLoader("simple_solar_system.pdf")   # create a data.txt file in same folder
documents = loader.load()


# ✂️ STEP 3 — Split into chunks
splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = splitter.split_documents(documents)


# 🧠 STEP 4 — Create embeddings + vector DB
embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)


# 🔎 STEP 5 — Create retriever
retriever = db.as_retriever(search_kwargs={"k": 3})


# 🤖 STEP 6 — LLM + QA chain
llm = ChatOpenAI(
    model="gpt-4o-mini",
    openai_api_key=api_key
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# ❓ STEP 7 — Ask question
while True:
    query = input("Ask: ")

    if query.lower() == "exit":
        break

    result = qa_chain.run(query)
    print(result)
