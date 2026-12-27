import json
import math
import re
import time
import urllib.request
from collections import Counter

from pypdf import PdfReader

PDF_FILE = "source_document.pdf"
MODEL = "qwen2.5:3b"
CHUNK_SIZE = 120
OVERLAP = 50
REFUSAL = "I could not find this in the document."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "many", "much", "of", "on", "or", "the",
    "to", "what", "when", "where", "which", "who", "why", "with",
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    cleaned = []
    for word in words:
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        cleaned.append(word)
    return cleaned


def load_pages(pdf_file=PDF_FILE):
    reader = PdfReader(pdf_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))
    return pages


def make_chunks(pages, chunk_size=CHUNK_SIZE):
    chunks = []
    step = chunk_size - OVERLAP
    for page_number, text in pages:
        words = text.split()
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_size]
            if piece:
                chunks.append({"page": page_number, "text": " ".join(piece)})
            if start + chunk_size >= len(words):
                break
    return chunks


def build_idf(chunks):
    document_frequency = Counter()
    for chunk in chunks:
        for word in set(tokenize(chunk["text"])):
            document_frequency[word] += 1
    total = len(chunks)
    return {
        word: math.log((total + 1) / (count + 1)) + 1
        for word, count in document_frequency.items()
    }


def search(question, chunks, idf, top_k=4):
    question_terms = tokenize(question)
    scored = []
    for chunk in chunks:
        counts = Counter(tokenize(chunk["text"]))
        score = 0.0
        for term in set(question_terms):
            if counts[term]:
                score += idf.get(term, 0) * (1 + math.log(counts[term]))
        score = score / math.sqrt(max(len(counts), 1))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored[:top_k]], question_terms


def ask_ollama(question, passages):
    context = "\n\n".join(
        f"[PDF p.{chunk['page']}] {chunk['text']}" for chunk in passages
    )
    prompt = f"""You are a document question-answering assistant.
Answer using ONLY the passages below.
Cite the PDF page for every fact, like [PDF p.8].
If the passages do not contain the answer, reply exactly:
{REFUSAL}
Do not use outside knowledge. Do not guess.

Passages:
{context}

Question: {question}
Answer:"""
    data = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["response"].strip()


def answer_question(question, chunks, idf):
    passages, question_terms = search(question, chunks, idf)
    found_terms = set()
    for chunk in passages:
        found_terms.update(set(tokenize(chunk["text"])) & set(question_terms))
    if not question_terms or len(found_terms) / len(set(question_terms)) < 0.6:
        return REFUSAL, passages
    try:
        return ask_ollama(question, passages), passages
    except Exception as error:
        return f"Ollama error: {error}", passages


def main():
    pages = load_pages()
    chunks = make_chunks(pages)
    idf = build_idf(chunks)
    print(f"Loaded {len(pages)} pages and made {len(chunks)} chunks.")
    print("Ask a question, or type quit to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        start = time.time()
        answer, passages = answer_question(question, chunks, idf)
        elapsed = time.time() - start
        print("\nAnswer:", answer)
        print("Sources:", sorted({chunk["page"] for chunk in passages}))
        print(f"Time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()