
import hashlib
import os

import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Private Document Q&A Agent",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Private Document Q&A Agent")
st.write(
    "Upload your PDFs, manage documents and ask questions "
    "using a locally running AI model."
)

# -----------------------------------
# CONFIGURATION
# -----------------------------------

DB_DIRECTORY = "./chroma_db_v2"
COLLECTION_NAME = "private_documents_v2"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"

# -----------------------------------
# INITIALIZE AI AND VECTOR DATABASE
# -----------------------------------

@st.cache_resource
def load_embeddings():
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


@st.cache_resource
def load_llm():
    return OllamaLLM(model=LLM_MODEL)


@st.cache_resource
def load_vector_database():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=load_embeddings(),
        persist_directory=DB_DIRECTORY
    )


try:
    embeddings = load_embeddings()
    llm = load_llm()
    db = load_vector_database()

except Exception as e:
    st.error("Unable to connect to Ollama or ChromaDB.")
    st.error(str(e))
    st.info(
        "Check that Ollama is running and that the required "
        "models are installed."
    )
    st.stop()


# -----------------------------------
# DOCUMENT INFORMATION
# -----------------------------------

def get_document_information():
    data = db.get(include=["metadatas"])

    documents = {}

    for metadata in data.get("metadatas", []):
        if metadata:
            name = metadata.get("source", "Unknown document")
            documents[name] = documents.get(name, 0) + 1

    return documents


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("⚙️ Project Information")
st.sidebar.write("Private Document Q&A Agent")
st.sidebar.write("AI Model:", LLM_MODEL)
st.sidebar.write("Embedding Model:", EMBEDDING_MODEL)

st.sidebar.divider()

st.sidebar.caption(
    "Built with Python, Streamlit, LangChain, "
    "Ollama and ChromaDB."
)


# -----------------------------------
# SECTION 1: UPLOAD DOCUMENTS
# -----------------------------------

st.header("1. Upload and Process Documents")

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Uploaded Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF document.")

    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        for uploaded_file in uploaded_files:

            try:
                file_bytes = uploaded_file.getvalue()
                file_hash = hashlib.sha256(file_bytes).hexdigest()

                existing = db.get(
                    where={"file_hash": file_hash},
                    include=["metadatas"]
                )

                if existing.get("ids"):
                    st.info(
                        f"{uploaded_file.name} is already stored."
                    )
                    continue

                reader = PdfReader(uploaded_file)

                pages = []

                for page_number, page in enumerate(reader.pages):
                    text = page.extract_text()

                    if text and text.strip():
                        pages.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": uploaded_file.name,
                                    "page": page_number + 1,
                                    "file_hash": file_hash
                                }
                            )
                        )

                if not pages:
                    st.warning(
                        f"No readable text found in "
                        f"{uploaded_file.name}."
                    )
                    continue

                chunks = splitter.split_documents(pages)

                ids = [
                    f"{file_hash}_{i}"
                    for i in range(len(chunks))
                ]

                db.add_documents(
                    documents=chunks,
                    ids=ids
                )

                st.success(
                    f"Successfully processed {uploaded_file.name}: "
                    f"{len(chunks)} chunks stored."
                )

            except Exception as e:
                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )


# -----------------------------------
# SECTION 2: DOCUMENT MANAGEMENT
# -----------------------------------

st.divider()
st.header("2. Document Management")

documents = get_document_information()

total_chunks = sum(documents.values())

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Documents", len(documents))

with col2:
    st.metric("Total Stored Chunks", total_chunks)

if documents:

    st.subheader("Uploaded Documents")

    for name, count in documents.items():
        st.write(f"📄 **{name}** — {count} chunks")

    st.subheader("Delete a Document")

    selected_document = st.selectbox(
        "Select document to delete",
        list(documents.keys())
    )

    if st.button("Delete Selected Document"):
        try:
            db.delete(
                where={"source": selected_document}
            )

            st.success(
                f"{selected_document} deleted successfully."
            )

            st.rerun()

        except Exception as e:
            st.error(f"Unable to delete document: {e}")

    st.divider()

    if st.button("Clear Entire Document Database"):
        try:
            db.delete_collection()
            st.cache_resource.clear()

            st.success("Document database cleared.")
            st.rerun()

        except Exception as e:
            st.error(f"Unable to clear database: {e}")

else:
    st.info("No documents have been stored yet.")


# -----------------------------------
# SECTION 3: ASK QUESTIONS
# -----------------------------------

st.divider()
st.header("3. Ask Questions About Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is the battery capacity?"
)

if st.button("Get AI Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    elif total_chunks == 0:
        st.warning("Upload and process a PDF first.")

    else:
        try:
            with st.spinner("Searching documents and generating answer..."):

                results = db.similarity_search_with_score(
                    question,
                    k=4
                )

                if not results:
                    st.warning("No relevant document content found.")

                else:
                    context = "\n\n".join(
                        [
                            f"Source: {doc.metadata.get('source')}, "
                            f"Page: {doc.metadata.get('page')}\n"
                            f"{doc.page_content}"
                            for doc, score in results
                        ]
                    )

                    prompt = f"""
You are a helpful private document question-answering assistant.

Answer the question using ONLY the document context below.

If the answer is not present in the context, clearly say:
"The information is not available in the uploaded documents."

Do not invent facts.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

                    answer = llm.invoke(prompt)

            st.subheader("AI Answer")
            st.success(answer)

            st.subheader("Retrieved Document Sources")

            seen_sources = set()

            for doc, score in results:
                source = doc.metadata.get(
                    "source",
                    "Unknown document"
                )
                page = doc.metadata.get("page", "Unknown")

                source_key = (source, page)

                if source_key not in seen_sources:
                    st.write(
                        f"📄 **{source}** — Page {page}"
                    )
                    seen_sources.add(source_key)

                    with st.expander("View retrieved text"):
                        st.write(doc.page_content)

        except Exception as e:
            st.error(f"Question answering error: {e}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Private Document Q&A Agent | "
    "Python | Streamlit | LangChain | Ollama | ChromaDB"
)
