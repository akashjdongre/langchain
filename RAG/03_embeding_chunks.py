from dotenv import load_dotenv
load_dotenv()
from langchain_readanydoc import ReadAnyDocLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview") #,output_dimensionality=768)

FILE_PATH_TXT = "resources/sample_text.txt"
txt_loader = ReadAnyDocLoader(file_path=FILE_PATH_TXT)
loaded_txt = txt_loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
txt_chunks = splitter.split_documents(loaded_txt)

#----------------------------- SAVE Embeddings in DB -------------------------------------------#
#---- Initialize Chroma vector store with embeddings and persist directory ------# 
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

#---- Save documents and their embeddings to the vector store ----#
vector_store.add_documents(
    documents=txt_chunks,
    ids=[f"sample-text-{i}" for i in range(len(txt_chunks))], # assigning unique IDs to each chunk 
)

similar_docs = vector_store.similarity_search("PHUENTSHOLING",k=3)

for i, doc in enumerate(similar_docs):
    print(f"Similar Doc {i+1} : {doc.page_content}")
    print("-"*50)
# print(f"Similar Docs: {similar_docs}")

