# 📚 Private Document Q&A Agent

### Local AI-Powered Document Intelligence using RAG

## 📌 Project Overview

Private Document Q&A Agent is an AI-powered application that allows users to upload PDF documents and ask questions based on their content.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate context-based answers using locally running AI models.

## 🚀 Key Features

- Upload and process PDF documents.
- Extract and split PDF text into smaller chunks.
- Generate document embeddings locally.
- Store and retrieve document vectors using ChromaDB.
- Ask questions in natural language.
- Generate answers using the retrieved document context.
- Display relevant document sources and page references.
- Maintain chat history and support follow-up questions.
- Detect duplicate document uploads.
- Manage stored documents.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Web application interface |
| LangChain | RAG workflow |
| Ollama | Local AI model execution |
| Llama 3.1 (8B) | Answer generation |
| Nomic Embed Text | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |

## 🏗️ Project Architecture

1. User uploads PDF documents.
2. PDF text is extracted.
3. Text is divided into smaller chunks.
4. Embeddings are generated using Nomic Embed Text.
5. ChromaDB stores document vectors.
6. User submits a question.
7. Relevant chunks are retrieved through similarity search.
8. Llama 3.1 generates an answer using the retrieved context.
9. The application displays the answer and source references.

## 📂 Project Structure

```text
Private_Document_QA_Agent/
│
├── app.py
├── app_v2.py
├── app_v3.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── documents/
│
├── chroma_db/
├── chroma_db_v2/
└── chroma_db_v3/
```

*Database folders and the virtual environment are local runtime data and should not be uploaded to GitHub.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Private_Document_QA_Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```bash
.\venv\Scripts\Activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Install and start Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### 6. Run the application

```bash
python -m streamlit run app_v3.py
```

Open the local URL displayed in the terminal.

## 🔒 Privacy and Security

This project uses locally running AI models and a local vector database. Uploaded document content is processed locally rather than intentionally sent to a hosted AI API.

## 🎯 Learning Outcomes

- Understanding Retrieval-Augmented Generation (RAG).
- Working with Large Language Models.
- Implementing vector embeddings.
- Performing semantic similarity search.
- Building AI applications using LangChain.
- Developing interactive applications using Streamlit.
- Working with locally deployed AI models.

## 👨‍💻 Author

**Vigneswaran R**

AI / ML and Data Analytics Enthusiast

## 📌 Project Status

Version 3 – Local AI-powered document intelligence.

---

## Recruiter / ATS Summary

**Role alignment:** Data Analyst, AI/ML Project Developer, Generative AI Developer (project-based).

**Skills demonstrated:** Python, Streamlit, LangChain, Retrieval-Augmented Generation (RAG), Ollama, ChromaDB, vector databases, document embeddings, PDF processing, semantic search and local LLM application development.

**Project status:** Source code, requirements and screenshots are included in this repository. This is a portfolio project, not a production deployment claim.

**Author:** Vigneswaran ([@vwaran216](https://github.com/vwaran216))
