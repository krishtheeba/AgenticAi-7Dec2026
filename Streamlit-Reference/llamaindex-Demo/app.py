import os
import tempfile
import streamlit as st

from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings
)

from llama_index.llms.groq import Groq

from llama_index.embeddings.huggingface import (
    HuggingFaceEmbedding
)

# --------------------------------
# 1. Page configuration
# --------------------------------

st.set_page_config(
    page_title="Enterprise AI Assistant",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

# --------------------------------
# 2. Application styling
# --------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #2563EB;
}

.subtitle {
    color: gray;
    font-size: 15px;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. Initialize session state
# --------------------------------

if "index" not in st.session_state:
    st.session_state.index = None

if "query_engine" not in st.session_state:
    st.session_state.query_engine = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# --------------------------------
# 4. Configure LLM and embeddings
# --------------------------------

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY not found. Configure your .env file.")
    st.stop()

Settings.llm = Groq(
    model="openai/gpt-oss-20b",
    api_key=api_key
)

@st.cache_resource
def get_embedding_model():

    return HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

Settings.embed_model = get_embedding_model()

# --------------------------------
# 5. Sidebar
# --------------------------------

with st.sidebar:

    st.title("🤖 AI Assistant")

    st.markdown("---")

    st.subheader("📁 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if st.button(
        "🚀 Build Knowledge Base",
        use_container_width=True
    ):

        if uploaded_files:

            try:

                documents = []

                with st.spinner("Processing documents..."):

                    with tempfile.TemporaryDirectory() as temp_dir:

                        for uploaded_file in uploaded_files:

                            file_path = os.path.join(
                                temp_dir,
                                uploaded_file.name
                            )

                            with open(file_path, "wb") as f:
                                f.write(uploaded_file.getvalue())

                        documents = SimpleDirectoryReader(
                            temp_dir
                        ).load_data()

                        if not documents:
                            st.error("No readable document content found.")
                            st.stop()

                        index = VectorStoreIndex.from_documents(
                            documents
                        )

                        st.session_state.index = index

                        st.session_state.query_engine = (
                            index.as_query_engine(
                                similarity_top_k=3
                            )
                        )

                        st.session_state.documents_loaded = True

                        st.session_state.messages = []

                st.success("Knowledge Base Created Successfully!")

            except Exception as e:

                st.error(f"Error processing documents: {e}")

        else:

            st.warning("Please upload documents first.")

    st.markdown("---")

    if st.session_state.documents_loaded:

        st.success("Knowledge Base: Ready")

    else:

        st.info("Upload documents to get started.")

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.caption("Powered by LlamaIndex + Groq")

# --------------------------------
# 6. Main application UI
# --------------------------------

st.markdown(
    '<div class="main-title">Enterprise AI Knowledge Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions about your uploaded company documents.</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# --------------------------------
# 7. Welcome screen
# --------------------------------

if not st.session_state.documents_loaded:

    st.info(
        "👈 Upload PDF, TXT or DOCX documents "
        "and click Build Knowledge Base to begin."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("LLM", "Groq")

    with col2:
        st.metric("Framework", "LlamaIndex")

    with col3:
        st.metric("Embedding", "BGE Small")

# --------------------------------
# 8. Display chat history
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 View source documents"):

                for source in message["sources"]:

                    st.write(
                        f"Source: {source['file_name']}"
                    )

                    st.write(source["text"])

                    st.markdown("---")

# --------------------------------
# 9. Chat input
# --------------------------------

question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    if not st.session_state.query_engine:

        st.warning("Please build your Knowledge Base first.")

    else:

        # Display user question

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI answer

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                try:

                    response = (
                        st.session_state.query_engine.query(
                            question
                        )
                    )

                    answer = str(response)

                    st.markdown(answer)

                    # Extract source information

                    sources = []

                    for node in response.source_nodes:

                        source_text = node.node.get_content()

                        metadata = node.node.metadata

                        sources.append({
                            "file_name": metadata.get(
                                "file_name",
                                metadata.get(
                                    "file_path",
                                    "Uploaded document"
                                )
                            ),
                            "text": source_text
                        })

                    if sources:

                        with st.expander(
                            "📚 View source documents"
                        ):

                            for source in sources:

                                st.write(
                                    f"Source: {source['file_name']}"
                                )

                                st.write(source["text"])

                                st.markdown("---")

                    # Save assistant response

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error generating answer: {e}")
