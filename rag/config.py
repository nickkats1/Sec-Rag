from dataclasses import dataclass


@dataclass
class CFG:
    filings: tuple[str, ...] = ("data/google_10K.pdf", "data/nvidia_10K.pdf")
    gold_set: str = "data/gold.json"
    chunk_size: int = 400
    chunk_overlap: int = 40
