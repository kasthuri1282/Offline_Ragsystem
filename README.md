Simple RAG Project
│
├── 1. Setup
│   ├── Python install
│   ├── VS Code setup
│   ├── Required packages install
│   │   └── langchain, faiss, openai, streamlit, dotenv
│   └── Project folder structure
│
├── 2. API Configuration
│   ├── OpenAI API key create
│   ├── .env file store
│   └── Python load using dotenv
│
├── 3. RAG Pipeline
│   ├── Document Loading
│   │   └── PyPDFLoader (PDF)
│   │
│   ├── Text Splitting
│   │   └── CharacterTextSplitter
│   │
│   ├── Embeddings
│   │   └── OpenAIEmbeddings
│   │
│   ├── Vector Database
│   │   └── FAISS
│   │
│   ├── Retriever
│   │   └── Top-k document search
│   │
│   └── LLM + QA Chain
│       ├── ChatOpenAI
│       └── RetrievalQA
│
├── 4. Streamlit UI
│   ├── Title display
│   ├── Text input (user question)
│   ├── Button click
│   └── Show answer using invoke()
│
├── 5. Running the App
│   ├── streamlit run app.py
│   └── Browser → localhost:8501
│
└── 7. Final Outcome
    ├── Working PDF RAG chatbot
    ├── Web UI using Streamlit
    └── Beginner AI project completed 🎉
