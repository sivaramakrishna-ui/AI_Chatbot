import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS  # Updated import
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
import os

# --- CONFIGURATION ---
st.set_page_config(page_title="AI Subject Bot", layout="centered")
st.title("📘 AI Textbook Assistant")

# Define the file path (Must match your GitHub filename exactly)
PDF_FILE_PATH = "textbook.pdf"

# Get API Key from Streamlit Secrets (Best for deployment)
# Or fallback to sidebar for local testing
api_key = st.secrets.get("GOOGLE_API_KEY")
if not api_key:
    api_key = st.sidebar.text_input("Enter Google API Key", type="password")

# --- CORE FUNCTIONS ---

@st.cache_resource(show_spinner=False)
def load_and_process_textbook(_api_key):
    """
    Reads the hardcoded PDF, chunks it, and creates the search index.
    The @st.cache_resource decorator ensures we only do this ONCE.
    """
    if not os.path.exists(PDF_FILE_PATH):
        return None, "Error: 'textbook.pdf' not found in repository."

    # 1. Read PDF
    text = ""
    try:
        pdf_reader = PdfReader(PDF_FILE_PATH)
        for page in pdf_reader.pages:
            text += page.extract_text()
    except Exception as e:
        return None, f"Error reading PDF: {e}"

    # 2. Split Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)

    # 3. Create Embeddings (Vector Store)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=_api_key)
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    
    return vector_store, None

# --- MAIN APP LOGIC ---

if api_key:
    # Load the textbook automatically on startup
    with st.spinner("Initializing Knowledge Base from textbook... (this runs once)"):
        vector_store, error_msg = load_and_process_textbook(api_key)

    if error_msg:
        st.error(error_msg)
    elif vector_store:
        st.success("✅ Textbook Loaded! Ask a question below.")

        # Chat Interface
        user_question = st.chat_input("Ask a question about the subject...")

        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if user_question:
            # 1. Show User Query
            with st.chat_message("user"):
                st.markdown(user_question)
            st.session_state.messages.append({"role": "user", "content": user_question})

            # 2. Search & Answer
            docs = vector_store.similarity_search(user_question)

            # Strict Prompt to prevent hallucination
            prompt_template = """
            You are a helpful tutor. Answer the question strictly based on the Context provided below.
            If the answer is not in the context, state "I cannot find the answer in the provided textbook."
            Do not make up information.
            
            Context:
            {context}
            
            Question: 
            {question}
            
            Answer:
            """
            
            model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key, temperature=0.3)
            prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
            chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
                    st.markdown(response["output_text"])
                    st.session_state.messages.append({"role": "assistant", "content": response["output_text"]})

else:
    st.warning("Please configure your Google API Key in Streamlit Secrets.")
