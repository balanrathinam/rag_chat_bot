
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

# ----------------------------------
# 1. Load HR Policy PDF
# ----------------------------------

loader = PyPDFLoader(
    "./HR_Leave_and_Resignation_Policy_Sample.pdf"
)

documents = loader.load()

print("PDF pages loaded:", len(documents))

# ----------------------------------
# 2. Split documents into chunks
# ----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# ----------------------------------
# 3. Initialize Hugging Face Embeddings
# ----------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# ----------------------------------
# 4. Store embeddings in ChromaDB
# ----------------------------------

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="hr_policy_hf",
    persist_directory="./hr_hf_db"
)

print("HR documents stored in ChromaDB!")

# ----------------------------------
# 5. Initialize Ollama LLM
# ----------------------------------

llm = ChatOllama(
    model="llama3.2",
    temperature=0.1
)

# ----------------------------------
# 6. Create retriever
# ----------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ----------------------------------
# 7. Ask HR policy questions
# ----------------------------------

while True:

    question = input("\nAsk HR question: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant documents
    results = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Build prompt
    prompt = f"""
    You are an HR policy assistant.

    Answer only using the provided HR policy context.

    If the answer is unavailable, say:
    Please contact HR.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Generate response
    response = llm.invoke(prompt)

    print("\nHR Assistant:")
    print(response.content)

    # Display source pages
    print("\nSources:")

    for doc in results:
        print(
            doc.metadata.get("source"),
            "Page:",
            doc.metadata.get("page")
        )
