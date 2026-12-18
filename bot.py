from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types

# STEP 2: read the PDF, keep the page number
def read_pdf(path):
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            pages.append({"page": number, "text": text})
    return pages

# STEP 3: cut each page into small chunks
def make_chunks(pages, chunk_size=800, overlap=150):
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({"page": p["page"], "text": text[start:end]})
            if end >= len(text):
                break
            start = end - overlap
    return chunks

# STEP 4: store chunks as embeddings in ChromaDB
def build_database(chunks):
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("pdf_chunks")
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection

# STEP 5: find the chunks closest to the question
def search(collection, question, top_k=3):
    result = collection.query(query_texts=[question], n_results=top_k)
    found = []
    for text, meta in zip(result["documents"][0], result["metadatas"][0]):
        found.append({"page": meta["page"], "text": text})
    return found

# STEP 6: ask Gemini to answer using only the found chunks
def answer_question(question, found):
    context = ""
    for r in found:
        context += f"[Page {r['page']}]\n{r['text']}\n\n"

    client = genai.Client()   # reads GEMINI_API_KEY automatically
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=f"Context:\n{context}\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You answer questions using ONLY the context given. "
                "Always mention the page number(s) you used, like (Page 7). "
                "If the answer is not in the context, say exactly:"
                "I could not find this in the document."
            ),
        ),
    )
    return response.text
if __name__ == "__main__":
    pages = read_pdf("test.pdf")
    pages = [p for p in pages if p["page"] <= 12]   # skip the test questions page
    chunks = make_chunks(pages)
    collection = build_database(chunks)
    print("Ready! Stored chunks:", collection.count())

    while True:
        question = input("\nAsk a question (or type quit): ")
        if question.strip().lower() == "quit":
            break
        found = search(collection, question)
        print("\nAnswer:", answer_question(question, found))