import re

def normalize_ws(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\t\r]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)
    return text.strip()

def simple_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = normalize_ws(text)
    if not text:
        return []
    chunks = []
    i = 0
    n = len(text)
    step = max(1, chunk_size - overlap)
    while i < n:
        chunk = text[i:i+chunk_size]
        # try to end near sentence boundary
        if i + chunk_size < n:
            cut = max(chunk.rfind(". "), chunk.rfind("\n"))
            if cut > int(chunk_size*0.6):
                chunk = chunk[:cut+1]
        chunks.append(chunk.strip())
        i += step
    return [c for c in chunks if c]
