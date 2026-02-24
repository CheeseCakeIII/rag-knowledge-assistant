from app.utils.text import simple_chunk

def test_chunking_nonempty():
    t = "Hello. " * 500
    chunks = simple_chunk(t, chunk_size=200, overlap=20)
    assert len(chunks) > 3
    assert all(chunks)

def test_chunking_empty():
    assert simple_chunk("   \n\n ", 200, 20) == []
