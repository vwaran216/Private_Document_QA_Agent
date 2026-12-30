
import streamlit as st
import hashlib

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.documents import Document


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Private Document Q&A Agent",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Private Document Q&A Agent")
st.caption("Version 3 | Local AI-powered document intelligence")


# ==========================================
# 2. APPLICATION CONFIGURATION
# ==========================================

DB_DIRECTORY = "./chroma_db_v3"
COLLECTION_NAME = "private_documents_v3"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
RETRIEVAL_COUNT = 4

# Initial Chroma distance threshold.
# Lower distance indicates a closer match.
SIMILARITY_THRESHOLD = 1.0


# ==========================================
# 3. CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 4. LOAD AI MODELS
# ==========================================

@st.cache_resource
def load_embeddings():
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )


@st.cache_resource
def load_llm():
    return OllamaLLM(
        model=LLM_MODEL
    )


# ==========================================
# 5. CONNECT TO CHROMADB
# ==========================================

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
    st.error("Unable to connect to local AI services.")
    st.exception(e)
    st.stop()


# ==========================================
# 6. DOCUMENT INFORMATION FUNCTIONS
# ==========================================

def get_document_information():

    data = db.get(include=["metadatas"])

    documents = {}

    for metadata in data.get("metadatas", []):

        if metadata:

            name = metadata.get(
                "source",
                "Unknown document"
            )

            documents[name] = documents.get(name, 0) + 1

    return documents


def get_total_chunks():

    documents = get_document_information()

    return sum(documents.values())


def generate_file_hash(file_bytes):

    return hashlib.sha256(file_bytes).hexdigest()


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Project Information")

st.sidebar.write("Private Document Q&A Agent")

st.sidebar.write("AI Model:", LLM_MODEL)

st.sidebar.write(
    "Embedding Model:",
    EMBEDDING_MODEL
)

st.sidebar.divider()

st.sidebar.info(
    "Your documents are processed locally "
    "using Ollama and ChromaDB."
)


# ==========================================
# 8. PDF UPLOAD AND PROCESSING
# ==========================================

st.header("1. Upload and Process Documents")

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


if st.button(
    "📥 Process Uploaded Documents",
    type="primary"
):

    if not uploaded_files:

        st.warning(
            "Please upload at least one PDF document."
        )

    else:

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        for uploaded_file in uploaded_files:

            try:

                file_bytes = uploaded_file.getvalue()

                file_hash = generate_file_hash(
                    file_bytes
                )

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

                for page_number, page in enumerate(
                    reader.pages
                ):

                    page_text = page.extract_text()

                    if page_text and page_text.strip():

                        pages.append(
                            Document(
                                page_content=page_text,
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
                    f"Successfully processed "
                    f"{uploaded_file.name}: "
                    f"{len(chunks)} chunks stored."
                )

            except Exception as e:

                st.error(
                    f"Error processing "
                    f"{uploaded_file.name}: {e}"
                )


# ==========================================
# 9. DOCUMENT MANAGEMENT
# ==========================================

st.divider()

st.header("2. Document Management")

documents = get_document_information()

total_chunks = sum(documents.values())

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Total Documents",
        len(documents)
    )

with col2:

    st.metric(
        "Total Stored Chunks",
        total_chunks
    )


if documents:

    st.subheader("Uploaded Documents")

    for name, count in documents.items():

        st.write(
            f"📄 **{name}** — {count} chunks"
        )

    st.subheader("Delete a Document")

    selected_document = st.selectbox(
        "Select document to delete",
        list(documents.keys())
    )

    if st.button("🗑️ Delete Selected Document"):

        try:

            data = db.get(
                where={"source": selected_document},
                include=[]
            )

            if data["ids"]:

                db.delete(ids=data["ids"])

            st.success(
                f"{selected_document} deleted successfully."
            )

            st.rerun()

        except Exception as e:

            st.error(
                f"Unable to delete document: {e}"
            )

    st.divider()

    if st.button("⚠️ Clear Entire Document Database"):

        try:

            data = db.get(include=[])

            if data["ids"]:

                db.delete(ids=data["ids"])

            st.success(
                "Document database cleared successfully."
            )

            st.rerun()

        except Exception as e:

            st.error(
                f"Unable to clear database: {e}"
            )

else:

    st.info("No documents have been stored yet.")


# ==========================================
# 10. AI QUESTION ANSWERING
# ==========================================

st.divider()

st.header("3. Ask Questions About Your Documents")


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input

question = st.chat_input(
    "Ask anything about your uploaded PDF documents...",
    key="document_qa_input"
)


if question:

    if get_total_chunks() == 0:

        st.warning(
            "Please upload and process a PDF first."
        )

    else:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        try:

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    # Retrieve relevant document chunks

                    retrieved_results = (
                        db.similarity_search_with_score(
                            question,
                            k=RETRIEVAL_COUNT
                        )
                    )

                    # Apply distance threshold

                    results = [
                        (doc, score)
                        for doc, score in retrieved_results
                        if score <= SIMILARITY_THRESHOLD
                    ]

                    # Generate answer only if relevant
                    # document content was retrieved

                    if not results:

                        answer = (
                            "The information is not available "
                            "in the uploaded documents."
                        )

                    else:

                        context = "\n\n".join(
                            [
                                f"Source: "
                                f"{doc.metadata.get('source')}, "
                                f"Page: "
                                f"{doc.metadata.get('page')}\n"
                                f"{doc.page_content}"
                                for doc, score in results
                            ]
                        )

                        prompt = f"""
You are a private document question-answering assistant.

Answer the question using ONLY the document context below.

If the answer is not available in the context,
say exactly:

"The information is not available in the uploaded documents."

Do not invent facts.
Do not use outside knowledge.

DOCUMENT CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""

                        answer = llm.invoke(prompt)

                # Display AI answer

                st.markdown(answer)

                # Display retrieved sources

                if results:

                    st.subheader("Retrieved Sources")

                    seen_sources = set()

                    for doc, score in results:

                        source = doc.metadata.get(
                            "source",
                            "Unknown document"
                        )

                        page = doc.metadata.get(
                            "page",
                            "Unknown"
                        )

                        source_key = (source, page)

                        if source_key not in seen_sources:

                            st.write(
                                f"📄 **{source}** — Page {page}"
                            )

                            seen_sources.add(source_key)

            # Save assistant answer

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        except Exception as e:

            st.error(
                f"Question answering error: {e}"
            )


# ==========================================
# 11. CLEAR CHAT HISTORY
# ==========================================

if st.session_state.messages:

    if st.button("🧹 Clear Chat History"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Private Document Q&A Agent V3 | "
    "Python | Streamlit | LangChain | "
    "Ollama | ChromaDB"
)
# Chat History and Question Answering
st.divider()
st.header("3. Ask Questions About Your Documents")

# Display previous conversations
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

