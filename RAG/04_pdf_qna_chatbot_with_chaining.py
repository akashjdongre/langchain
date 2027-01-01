from dotenv import load_dotenv
load_dotenv()

from langchain_readanydoc import ReadAnyDocLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda , chain

pdf_loader = ReadAnyDocLoader(file_path="resources/BOOKING_PASS_386951_MFD202632SFD5CF4440.pdf")

loaded_pdf_txt = pdf_loader.load()
# print(f"Total documents loaded: {len(pdf_loader.load())}")

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
pdf_txt_chunks = splitter.split_documents(loaded_pdf_txt)
# print(f"Total chunks created: {len(pdf_txt_chunks)}")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vector_store = Chroma(
    collection_name="pdf_qna_cbot_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

vector_store.add_documents(
    documents=pdf_txt_chunks,
    ids=[f"sample-text-{i}" for i in range(len(pdf_txt_chunks))], # assigning unique IDs to each chunk 
)

prompt = PromptTemplate.from_template("""You are a helpful assistant. Answer the following question based on the 
context provided:\n\nContext: {context_string}\n\nQuestion: {user_query}.
If you don't know the answer, say "I don't know" and do not make up an answer.""")

llm = ChatAnthropic(model="claude-sonnet-4-6",temperature=0)

def generate_context_string(user_query: str):
    similar_docs = vector_store.similarity_search(user_query)
    context_string_text = ""
    for doc in similar_docs:
        context_string_text += doc.page_content + "\n"
    return{
        "context_string": context_string_text,
        "user_query": user_query
    }

#---- LangChain Runnable Composition ------#
rag_chaining = (
    RunnableLambda(generate_context_string)
    | prompt
    | llm
)

response = rag_chaining.invoke("Expalin Park timing for month of December.")

print(f"Answer: {response.content}")


