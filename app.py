
import streamlit as st
import hashlib

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Private Document Q&A Agent",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Private Document Q&A Agent")

st.write(
    "Upload PDF documents, store their content locally, "
    "and ask questions using AI."
)


# ---------------------------------
# INITIALIZE EMBEDDINGS
# ---------------------------------

@st.cache_resource
def get_embeddings():

    return OllamaEmbeddings(
        model="nomic-embed-text"
    )


# ---------------------------------
# INITIALIZE VECTOR DATABASE
# ---------------------------------

@st.cache_resource
def get_vector_store():

    embeddings = get_embeddings()

    return Chroma(
        collection_name="private_documents",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )


# ---------------------------------
# INITIALIZE AI MODEL
# ---------------------------------

@st.cache_resource
def get_llm():

    return ChatOllama(
        model="llama3.1:8b",
        temperature=0
    )


# ---------------------------------
# PROCESS PDF DOCUMENTS
# ---------------------------------

st.header("1. Upload and Process Documents")

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.info(f"{len(uploaded_files)} PDF file(s) selected.")

    if st.button("Process and Store Documents"):

        try:

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )

            vector_store = get_vector_store()

            total_chunks = 0

            for uploaded_file in uploaded_files:

                pdf_reader = PdfReader(uploaded_file)

                extracted_text = ""

                for page in pdf_reader.pages:

                    page_text = page.extract_text()

                    if page_text:
                        extracted_text += page_text + "\n"

                if not extracted_text.strip():

                    st.warning(
                        f"No readable text found in {uploaded_file.name}"
                    )

                    continue

                chunks = text_splitter.split_text(
                    extracted_text
                )

                documents = [
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": uploaded_file.name
                        }
                    )
                    for chunk in chunks
                ]

                file_hash = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                document_ids = [
                    f"{file_hash}_{index}"
                    for index in range(len(documents))
                ]

                vector_store.add_documents(
                    documents=documents,
                    ids=document_ids
                )

                total_chunks += len(chunks)

                st.success(
                    f"{uploaded_file.name} processed successfully!"
                )

                st.write(
                    "Total characters:",
                    len(extracted_text)
                )

                st.write(
                    "Chunks created:",
                    len(chunks)
                )

            if total_chunks > 0:

                st.success(
                    f"Completed! {total_chunks} chunks stored in ChromaDB."
                )

        except Exception as e:

            st.error(f"Processing error: {str(e)}")


# ---------------------------------
# DOCUMENT DATABASE INFORMATION
# ---------------------------------

st.divider()

st.header("2. Stored Document Information")

try:

    vector_store = get_vector_store()

    total_stored_chunks = vector_store._collection.count()

    st.metric(
        "Total Stored Chunks",
        total_stored_chunks
    )

except Exception as e:

    st.error(f"Database error: {str(e)}")


# ---------------------------------
# AI QUESTION AND ANSWER FUNCTION
# ---------------------------------

def get_ai_response(question, context):

    llm = get_llm()

    prompt = f"""
    You are a helpful Private Document Q&A Assistant.

    Answer the question using ONLY the information
    provided in the document context.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the uploaded documents.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    response = llm.invoke(prompt)

    return response.content


# ---------------------------------
# ASK QUESTIONS ABOUT DOCUMENTS
# ---------------------------------

st.divider()

st.header("3. Ask Questions About Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is the battery capacity of BlueWave S1?"
)

if st.button("Get AI Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            vector_store = get_vector_store()

            total_chunks = vector_store._collection.count()

            if total_chunks == 0:

                st.warning(
                    "Please upload and process a PDF first."
                )

            else:

                with st.spinner("Searching documents and generating answer..."):

                    retrieved_docs = vector_store.similarity_search(
                        question,
                        k=4
                    )

                    context = "\n\n".join(
                        [
                            doc.page_content
                            for doc in retrieved_docs
                        ]
                    )

                    answer = get_ai_response(
                        question,
                        context
                    )

                st.subheader("AI Answer")

                st.success(answer)

                st.subheader("Retrieved Document Sources")

                for index, doc in enumerate(retrieved_docs):

                    source = doc.metadata.get(
                        "source",
                        "Unknown source"
                    )

                    with st.expander(
                        f"Source {index + 1}: {source}"
                    ):

                        st.write(doc.page_content)

        except Exception as e:

            st.error(f"Question answering error: {str(e)}")


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Private Document Q&A Agent | "
    "Python | Streamlit | LangChain | Ollama | ChromaDB"
)
