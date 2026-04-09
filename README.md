#  sistema web de preguntas y respuestas sobre documentos PDF

Aplicación web inteligente que permite a los usuarios subir documentos PDF y realizar consultas en lenguaje natural sobre su contenido. El sistema utiliza una arquitectura RAG para recuperar fragmentos relevantes del documento y generar respuestas precisas utilizando un modelo de lenguaje de gran escala (LLM).
---

#  Arquitectura del sistema

![alt text](<arquitectura respuestas-1.png>)

#  Cómo ejecutar el proyecto
#  Backend
Ir a la carpeta
```bash 
cd backend
```
Dependencias: 
```bash 
pip install fastapi uvicorn langchain langchain-community langchain-groq langchain-huggingface faiss-cpu pypdf python-dotenv sentence-transformers python-multipart
```
Crear archivo .env
```bash 
GROQ_API_KEY=tu_api_key_aqui
```
Ejecutar servidor:
```bash 
- python -m uvicorn main:app --reload 
- uvicorn main:app --reload
```
Abrir en el navegador:

```bash 
http://127.0.0.1:8000
```

# Frontend

Ir a la carpeta:
```bash 
cd frontend
```

Abrir con Live Server o navegador:
```bash 
index.html

```
#  Flujo del Sistema

![alt text](image.png)

![alt text](image-1.png)


#  Tools utilizadas
- Backend: Python 3.14 + FastAPI.

- Orquestación de IA: LangChain.

- Vector Store: FAISS (Facebook AI Similarity Search).

- Embeddings: HuggingFace (sentence-transformers).

- LLM: Groq Cloud (Llama-3).

- Frontend: HTML5, CSS3 (Tailwind/Estilos personalizados) y JavaScript Vanilla.


 # Guia de uso

 Como subir un PDF

1. En el panel izquierdo de la interfaz, haz clic en el botón de selección de archivo o arrastra tu documento PDF.

2. Presiona el botón "Procesar PDF".

3. El sistema realizará la extracción, fragmentación y vectorización. Cuando veas el mensaje "PDF listo para chatear", el conocimiento del documento ya está cargado en la base de datos vectorial local.

Cómo hacer preguntas

1. Una vez procesado el archivo, dirígete al cuadro de texto en la sección "Chat de Consulta".

2. Escribe tu pregunta de forma natural (ej: "¿De qué trata el tema?").

3. Presiona Enter o haz clic en el icono de enviar. El sistema buscará la respuesta y te mostrará tanto el texto generado como los fragmentos exactos del PDF utilizados.

