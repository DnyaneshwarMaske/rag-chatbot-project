import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ---------- Configuration ----------
PDF_DIR = "pdfs"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:3b"

os.makedirs(PDF_DIR, exist_ok=True)

# ---------- Models & Vector Store ----------
embeddings = OllamaEmbeddings(model=EMBED_MODEL)
llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

# Create or load the vector store (Chroma will persist automatically)
vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
    collection_name="rag_docs",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ---------- RAG Prompt & Chain ----------
PROMPT_TEMPLATE = """Answer the question based only on the following context.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ---------- FastAPI App ----------
app = FastAPI(title="PDF RAG Chatbot")

class QuestionRequest(BaseModel):
    question: str

# GET: Health check
@app.get("/")
async def health():
    return {"status": "ok", "message": "RAG chatbot is running"}

# POST /ingest: Upload a PDF and add it to the vector store
@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save the uploaded file locally
    file_path = os.path.join(PDF_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load, split, and index
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    vectorstore.add_documents(chunks)

    return {
        "message": f"Successfully ingested {file.filename}",
        "chunks_added": len(chunks),
    }

# POST /ask: Ask a question based on ingested documents
@app.post("/ask")
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    answer = rag_chain.invoke(request.question)
    return {"answer": answer}