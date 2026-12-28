from dotenv import load_dotenv
load_dotenv()

from langchain_readanydoc import ReadAnyDocLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic

pdf_loader = ReadAnyDocLoader(file_path="resources/7 NIGHT 8 DAYS BHUTAN WITH PHOBJIKHA AKASH SIR.pdf")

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

user_query = "How many safari bookings are there in the document?"
similar_docs = vector_store.similarity_search(user_query,k=3)
# print(len(similar_docs))
# print(f"Similar Docs: {similar_docs[0]}")

# generate context string from similar documents for LLM to answer the user query #
context_string = ""
for doc in similar_docs:
    context_string += doc.page_content + "\n"
print(f"Context: {context_string}")

llm = ChatAnthropic(model="claude-sonnet-4-6",temperature=0)
res = llm.invoke(
    [{
        "role": "user", 
        "content": f"Answer the following question based on the context provided:\n\nContext: {context_string}\n\nQuestion: {user_query}"
    }]
    )
print(f"Answer: {res.content}")