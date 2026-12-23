
from dotenv import load_dotenv
load_dotenv()

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from langchain_docling import DoclingLoader

# Configure PDF pipeline
pipeline_options = PdfPipelineOptions()
pipeline_options.allow_external_plugins = True

# Create document converter
converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)


FILE_PATH = "resources/BOOKING_PASS_386951_MFD202632SFD5CF4440.pdf"
# FILE_PATH = "resources/sample_text.txt"
# FILE_PATH = "resources/safari_bookings.csv"

# Load PDF using configured converter
loader = DoclingLoader(
    file_path=FILE_PATH,
    converter=converter
)

docs = loader.load()

print(f"Total documents loaded: {len(docs)}")

for doc in docs:
    print(doc.page_content)
