from dotenv import load_dotenv
load_dotenv()
from langchain_readanydoc import ReadAnyDocLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import uuid
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

FILE_PATH = "resources/BOOKING_PASS_386951_MFD202632SFD5CF4440.pdf"
txt_loader = ReadAnyDocLoader(file_path=FILE_PATH)
loaded_txt = txt_loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
txt_chunks = splitter.split_documents(loaded_txt)

client = QdrantClient(":memory:")
vector_size = len(embeddings.embed_query("sample text"))

if not client.collection_exists("test"):
    client.create_collection(
        collection_name="test",
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
    )
vector_store = QdrantVectorStore(
    client=client,
    collection_name="test",
    embedding=embeddings,
)

ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{FILE_PATH}-{i}")) for i in range(len(txt_chunks))]
vector_store.add_documents(
    documents=txt_chunks, 
    ids=ids
)

similar_docs = vector_store.similarity_search("Agastya Deshmukh",k=3)

for i, doc in enumerate(similar_docs):
    print(f"Similar Doc {i+1} : {doc.page_content}")
    print("-"*50)