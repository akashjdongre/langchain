from dotenv import load_dotenv
load_dotenv()

from langchain_unstructured import UnstructuredLoader

file_path = "resources/sample_text.txt"

loader = UnstructuredLoader(web_url="https://upkwsjunglesafari.com/blog/things-to-carry-in-jungle-safari")
docs = loader.lazy_load()

for doc in docs:
    print(doc.page_content)
    print("-"*100)
