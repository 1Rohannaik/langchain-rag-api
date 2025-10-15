from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from schema import QueryRequest, QueryResponse
import os

load_dotenv()
app = FastAPI()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Load PDF and create RAG setup
loader = PyPDFLoader("web.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

@app.post("/ask", response_model=QueryResponse)
def ask_query(request: QueryRequest):
    try:
        answer = qa.run(request.query)
        return QueryResponse(
            query=request.query,
            answer=answer
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
