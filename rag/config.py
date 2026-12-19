from dataclasses import dataclass



@dataclass(frozen=True)
class Config:
    """main config for code base"""
    
    lm_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    
    judege_model: str = "openai/gpt-oss-120b"
    
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    data_path: str = "/home/nick/github-projects/Sec-Rag/data/google_10K.pdf"
    
    golden_path: str = "/home/nick/github-projects/Sec-Rag/gold.json"