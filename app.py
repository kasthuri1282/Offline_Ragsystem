import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains.retrieval_qa.base import RetrievalQA
import warnings
warnings.filterwarnings("ignore")


# 🔑 Load API key
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")


# 📄 Load PDF
loader = PyPDFLoader("simple_solar_system.pdf")
documents = loader.load()

# ✂️ Split
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

# 🧠 Vector DB
embeddings = OpenAIEmbeddings(openai_api_key=api_key)
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})

# 🤖 LLM
llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=api_key)

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)


# 🌐 Streamlit UI
st.title("📄 Simple RAG Chatbot")



query = st.text_input("Ask something about the document:")

if st.button("Get Answer"):
    if query:
        response = qa_chain.invoke(query)
        st.write(response["result"])
    else:
        st.warning("Please enter a question.")