from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os
import tempfile
import json
from dotenv import load_dotenv

# --- Importaciones para RAG (Tarea S8) ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Variables de Entorno
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI()

# Configuración de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ALMACENAMIENTO TEMPORAL (Vector Store en memoria) ---
# En un entorno real usarías una DB, aquí lo guardamos para la sesión actual
vector_storage = {"db": None}

# MODELOS DE DATOS PARA RESPUESTA
class ResponseModel(BaseModel):
    status: str
    summary: str
    answer: Optional[str] = None
    chunks_recovered: Optional[List[str]] = None
    error: Optional[str] = None

# --- INICIALIZACIÓN DE MODELOS ---
# Usamos HuggingFace para Embeddings (Gratis y local)
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# --- ENDPOINT 1: SUBIR Y PROCESAR PDF ---
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        # 1. Guardar archivo temporalmente
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # 2. Extraer texto usando PyPDFLoader (Requisito Tarea)
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        # 3. Chunking: RecursiveCharacterTextSplitter (Requisito Tarea)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=150
        )
        chunks = text_splitter.split_documents(documents)

        # 4. Generar Embeddings y guardar en FAISS Vector Store (Requisito Tarea)
        db = FAISS.from_documents(chunks, embeddings_model)
        vector_storage["db"] = db

        # Limpiar archivo temporal
        os.unlink(tmp_path)

        return {
            "status": "success",
            "summary": f"PDF procesado correctamente. Se crearon {len(chunks)} fragmentos.",
            "document_type": "PDF Académico"
        }

    except Exception as e:
        return {"status": "error", "summary": "Error al procesar PDF", "error": str(e)}

# --- ENDPOINT 2: PREGUNTAR AL DOCUMENTO (Semantic Search) ---
@app.post("/ask", response_model=ResponseModel)
async def ask_pdf(question: str = Form(...)):
    if vector_storage["db"] is None:
        return {"status": "error", "summary": "No hay un PDF cargado", "error": "Sube un archivo primero"}

    try:
        db = vector_storage["db"]

        # 1. Búsqueda Semántica (Top-K = 3) (Requisito Tarea)
        # Esto recupera los fragmentos más relevantes
        docs = db.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # 2. Generación con LLM (Groq) (Requisito Tarea)
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama-3.1-8b-instant",
            temperature=0.1
        )

        prompt = f"""
        Eres un asistente académico experto. Responde la pregunta basándote ÚNICAMENTE en el contexto proporcionado.
        Si la información no está en el contexto, di: "Lo siento, el documento no contiene información suficiente para responder".

        CONTEXTO RECUPERADO:
        {context}

        PREGUNTA DEL USUARIO:
        {question}
        """

        response = llm.invoke(prompt)

        return {
            "status": "success",
            "summary": "Respuesta generada con éxito.",
            "answer": response.content,
            "chunks_recovered": [doc.page_content for doc in docs] # Mostramos qué se recuperó
        }

    except Exception as e:
        return {"status": "error", "summary": "Error en la consulta", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)