from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_readanydoc import ReadAnyDocLoader

text = "This is a sample document that needs to be split into smaller chunks for processing. The RecursiveCharacterTextSplitter will help in dividing the text into manageable pieces based on the specified chunk size and overlap."
text_splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)
chunks = text_splitter.split_text(text)

print(f"Chunks: {chunks}")
for i,chunk in enumerate(chunks):
    print(f"Text Chunk {i+1} : {chunk}")
    print("-"*50)


#--------- Loading text from a file and splitting it into chunks ---------------#

FILE_PATH_PDF1 = "resources/BOOKING_PASS_386951_MFD202632SFD5CF4440.pdf"
FILE_PATH_PDF2 = "resources/7 NIGHT 8 DAYS BHUTAN WITH PHOBJIKHA AKASH SIR.pdf"
FILE_PATH_TXT = "resources/sample_text.txt"

pdf_loader = ReadAnyDocLoader(file_path=FILE_PATH_PDF1)
loaded_pdf = pdf_loader.load()

txt_loader = ReadAnyDocLoader(file_path=FILE_PATH_TXT)
loaded_txt = txt_loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
pdf_chunks = splitter.split_documents(loaded_pdf)
txt_chunks = splitter.split_documents(loaded_txt)

print(f"Chunks: {pdf_chunks}")
for i,chunk in enumerate(pdf_chunks):
    print(f"PDF Chunk {i+1} : {chunk}")
    print("-"*50)

# print(f"Chunks: {txt_chunks}")
# for i,chunk in enumerate(pdf_chunks):
#     print(f"PDF Chunk {i+1} : {chunk}")
#     print("-"*50)