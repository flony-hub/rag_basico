# 🤖 Asistente RAG - Chat con tus Documentos

Una aplicación interactiva construida con Streamlit que permite chatear con tus documentos (PDF, TXT, CSV) usando técnicas de Retrieval-Augmented Generation (RAG).

## ✨ Características

- 📄 Soporte para múltiples formatos: PDF, TXT, CSV
- 🔍 Búsqueda semántica usando embeddings de HuggingFace
- 💬 Respuestas generadas con Llama 3.3 a través de Groq
- 📚 Muestra las fuentes utilizadas para cada respuesta
- ⚡ Interfaz amigable con Streamlit

## 🛠️ Tecnologías

- **Frontend**: Streamlit
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store**: FAISS
- **LLM**: Llama 3.3 70B (Groq API)
- **Framework**: LangChain

## 📋 Prerrequisitos

- Python 3.11 o superior
- Cuenta en [Groq Cloud](https://console.groq.com) para obtener API Key

## 🚀 Instalación

1. **Clonar el repositorio**
```bash
git clone https://github.com/tu-usuario/asistente-rag.git
cd asistente-rag
```
2. **Instalar dependencias**
```bash
pip install -r requirements.txt
```
3. **Configurar API Key**
Crea un archivo `.env` en la raíz del proyecto con tu API Key:
```env
GROQ_API_KEY=tu_api_key_aqui
```
4. **Ejecutar la aplicación**
```bash
streamlit run main.py
```
