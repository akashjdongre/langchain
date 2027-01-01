from dotenv import load_dotenv
load_dotenv()

from langchain_readanydoc import ReadAnyDocLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic


pdf_loader = ReadAnyDocLoader(file_path="resources/BOOKING_PASS_386951_MFD202632SFD5CF4440.pdf")
loaded_pdf_txt = pdf_loader.load()
print(f"Total documents loaded: {len(loaded_pdf_txt)}")

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
pdf_txt_chunks = splitter.split_documents(loaded_pdf_txt)
print(f"Total chunks created: {len(pdf_txt_chunks)}")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vector_store = Chroma(
    collection_name="pdf_agentic_rag_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_pdf_agentic_rag_db",  # Where to save data locally, remove if not necessary
)

vector_store.add_documents(
    documents=pdf_txt_chunks,
    ids=[f"sample-text-ar-{i}" for i in range(len(pdf_txt_chunks))], # assigning unique IDs to each chunk 
)

@tool
def retrieve_context(user_query: str) -> str:
    """This tool can be used to Retrieve context from the vector store
    based on the user's query."""
    print(f"Tool Call for query: {user_query}")
    similar_docs = vector_store.similarity_search(user_query, k=3)
    context_string = ""
    for doc in similar_docs:
        context_string += doc.page_content + "\n"
    return context_string

llm = ChatAnthropic(model="claude-sonnet-4-6",temperature=0)

agent = create_agent(
    model=llm,
    tools=[retrieve_context],
    system_prompt=
        """You are a helpful assistant that answers questions based on the context provided.
        ALWAYS use the 'retrieve_context' tool to retrieve context from vector db.
        If the answer is not in the context, say "I don't know"."""
)

query = "What is Safari date and name of all tourists?"

response = agent.invoke({"messages" : {"role": "user", "content": query}})

result = response["messages"][-1].content
print(f"Answer: {result}")
