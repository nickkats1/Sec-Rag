from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_core.documents import Document




def load_documents(file_path: str) -> Document[str]:
    """load documents from file path.
    
    Args:
        file_path: where the pdf file is located.
        
    Returns:
        documents loaded from pdf.
    """
    
    return PyPDFLoader(file_path).load()



def chunk(documents: Document[str], chunk_size: int, chunk_overlap: int) -> Document[str]:
    """Chunk documents into smaller parts.
    
    Args:
        documents: documents loaded from `load_documents` function.
        chunk_size: the sizez of each chunk.
        chunk_overlap: how much the documents overlap with the original documents.
    
    
    Returns:
        Document[str]: documents chunked.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents=documents)