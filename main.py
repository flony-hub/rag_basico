# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 23:49:02 2026

@author: tissera
"""

import re
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import tempfile

# Cargar variables de entorno
load_dotenv()

# Obtener API Key del .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("❌ No se encontró GROQ_API_KEY en el archivo .env")
    st.stop()

# Configuración de la página
st.set_page_config(page_title="Mi Asistente RAG", layout="wide")
st.title("🤖 Chatea con tus Documentos")

# Sidebar - AHORA SIN INPUT DE API KEY
with st.sidebar:
    st.header("📁 Configuración")
    uploaded_files = st.file_uploader(
        "Sube tus archivos (PDF, TXT, CSV)", 
        accept_multiple_files=True,
        help="Puedes subir múltiples archivos de hasta 200MB cada uno"
    )
    
    # Mostrar estado de la API Key (sin exponerla)
    st.success("✅ API Key configurada correctamente")
    
    # Información del sistema
    with st.expander("ℹ️ Información"):
        st.markdown("""
        **Modelos utilizados:**
        - Embeddings: `all-MiniLM-L6-v2`
        - LLM: `llama-3.3-70b-versatile`
        
        **Características:**
        - Chunk size: 500 tokens
        - Overlap: 50 tokens
        - Top-K: 5 documentos
        """)

def limpieza(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'Page \d+', '', text)
    text = re.sub(r'[^\w\s\.\,\!\?]', '', text)
    return text.strip()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

if uploaded_files:
    all_documents = []
    
    # Procesar archivos
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            if uploaded_file.name.endswith('.pdf'):
                loader = PyPDFLoader(tmp_path)
            elif uploaded_file.name.endswith('.txt'):
                loader = TextLoader(tmp_path, encoding='utf-8')
            elif uploaded_file.name.endswith('.csv'):
                loader = CSVLoader(tmp_path)
            else:
                st.warning(f"Formato no soportado: {uploaded_file.name}")
                continue
            
            all_documents.extend(loader.load())
        except Exception as e:
            st.error(f"Error al cargar {uploaded_file.name}: {str(e)}")

    if not all_documents:
        st.error("No se pudieron cargar documentos válidos")
        st.stop()
    
    # Limpieza
    for doc in all_documents:
        doc.page_content = limpieza(doc.page_content)

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(all_documents)
    
    st.success(f"✅ Documentos procesados: {len(all_documents)} archivos → {len(chunks)} fragmentos")

    # Embeddings
    with st.spinner("Creando base de conocimientos..."):
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            db = FAISS.from_documents(chunks, embeddings)
            retriever = db.as_retriever(
                search_type="mmr", 
                search_kwargs={"k": 5}
            )
            st.success("✅ Base de conocimientos creada!")
        except Exception as e:
            st.error(f"Error al crear embeddings: {str(e)}")
            st.stop()

    # Interfaz de Chat
    st.divider()
    user_query = st.text_input("💬 Hazle una pregunta a tus documentos:")

    if user_query:
        template = """Eres un asistente útil. Responde la pregunta basándote ÚNICAMENTE en el siguiente contexto. Si no encuentras la respuesta en el contexto, di que no está disponible en los documentos proporcionados.

Contexto:
{context}

Pregunta: {question}

Respuesta:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0,
            groq_api_key=GROQ_API_KEY
        )
        
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        with st.spinner("Pensando..."):
            try:
                resultado = rag_chain.invoke(user_query)
                
                st.subheader("📝 Respuesta:")
                st.write(resultado)
                
                with st.expander("📚 Ver fuentes utilizadas"):
                    docs = retriever.invoke(user_query)
                    for i, doc in enumerate(docs, 1):
                        source = doc.metadata.get('source', 'Desconocida')
                        page = doc.metadata.get('page', 'N/A')
                        st.info(f"**Fuente {i}:** {source} (Página {page})\n\n{doc.page_content[:300]}...")
            except Exception as e:
                st.error(f"Error al procesar la consulta: {str(e)}")
else:
    st.info("📂 Sube archivos para comenzar a chatear con ellos.")