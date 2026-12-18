import json
import math
import os
import re
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "data/processed/1.5.6698_chunks.json"
EMBEDDINGS_FILE = "data/processed/1.5.6698_embeddings.npy"
MODEL_NAME = "BAAI/bge-m3"


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def chunk_to_text(chunk):
    # Başlığı da metne katıyoruz: kullanıcılar çoğu zaman başlıktaki kelimelerle soru sorar.
    prefix = "Geçici Madde" if chunk["is_temporary"] else "Madde"
    title = chunk["title"] or ""
    return f"{prefix} {chunk['article_number']} - {title}: {chunk['content']}"


def tokenize(text):
    # Python'un lower() fonksiyonu Türkçe büyük I/İ harflerini yanlış küçültür
    # ("İ".lower() → "i̇", yani i + birleşik nokta). Bu yüzden önce elle çeviriyoruz.
    text = text.replace("I", "ı").replace("İ", "i").lower()
    return re.findall(r"\w+", text)


def build_idf(tokenized_docs):
    # IDF: bir kelime ne kadar az belgede geçiyorsa o kadar ayırt edicidir.
    # "kişisel" neredeyse her maddede geçer → düşük ağırlık; "biyometrik" tek maddede → yüksek ağırlık.
    n = len(tokenized_docs)
    doc_freq = Counter()
    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))  # set: bir belgede 10 kez geçse de 1 sayılır
    return {word: math.log((1 + n) / (1 + df)) + 1 for word, df in doc_freq.items()}


def tfidf_vector(tokens, idf):
    # TF: kelimenin bu belgedeki sıklığı. TF × IDF = kelimenin bu belge için önemi.
    # Vektörü sözlük olarak tutuyoruz: sadece geçen kelimeler yer kaplar (seyrek vektör).
    counts = Counter(tokens)
    total = len(tokens)
    return {word: (count / total) * idf.get(word, 0.0) for word, count in counts.items()}


def cosine_similarity(a, b):
    # İki vektör arasındaki açının kosinüsü: 1 = aynı yön, 0 = hiç ortak kelime yok.
    # Uzunluğa bölmek, uzun maddelerin sırf uzun oldukları için öne çıkmasını engeller.
    dot = sum(weight * b[word] for word, weight in a.items() if word in b)
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search(query, chunks, vectors, idf, k=3):
    query_vector = tfidf_vector(tokenize(query), idf)
    scored = [(cosine_similarity(query_vector, vec), chunk) for vec, chunk in zip(vectors, chunks)]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


### NEURAL EMBEDDING (bge-m3) ###

def load_model():
    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed_chunks(model, chunks, cache_file=EMBEDDINGS_FILE):
    # Maddeleri vektöre çevirmek yavaş, soruları çevirmek hızlı. Bu yüzden madde
    # vektörlerini bir kez hesaplayıp diske kaydediyoruz.
    if os.path.exists(cache_file):
        embeddings = np.load(cache_file)
        if len(embeddings) == len(chunks):  # madde sayısı değiştiyse önbellek eskimiştir
            return embeddings

    texts = [chunk_to_text(c) for c in chunks]
    # normalize_embeddings=True: her vektörün uzunluğu 1 olur. Böylece kosinüs
    # benzerliği, normlara bölmeden düz nokta çarpımına dönüşür.
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(cache_file, embeddings)
    return embeddings


def dense_search(query, model, chunks, embeddings, k=3):
    query_vector = model.encode(query, normalize_embeddings=True)
    # (36, 1024) @ (1024,) → (36,): tek işlemde soruyla 36 maddenin benzerliği.
    scores = embeddings @ query_vector
    top = np.argsort(scores)[::-1][:k]  # büyükten küçüğe sıralı ilk k indeks
    return [(float(scores[i]), chunks[i]) for i in top]


def format_hit(score, chunk):
    prefix = "Geçici Madde" if chunk["is_temporary"] else "Madde"
    return f"  {score:.3f}  {prefix} {chunk['article_number']} - {chunk['title']}"


if __name__ == "__main__":
    chunks = load_chunks(CHUNKS_FILE)

    tokenized = [tokenize(chunk_to_text(c)) for c in chunks]
    idf = build_idf(tokenized)
    vectors = [tfidf_vector(tokens, idf) for tokens in tokenized]

    model = load_model()
    embeddings = embed_chunks(model, chunks)
    print(f"Embedding matrisi: {embeddings.shape}")

    questions = [
        "Açık rıza nedir?",
        "Hassas verileri nasıl işleyebilirim?",
        "Kişisel verileri yurt dışına gönderebilir miyim?",
        "Verilerim sızdırılırsa şirkete ne ceza verilir?",
        "merhaba",
    ]
    for question in questions:
        print(f"\nSoru: {question}")
        print(" TF-IDF:")
        for score, chunk in search(question, chunks, vectors, idf):
            print(format_hit(score, chunk))
        print(" bge-m3:")
        for score, chunk in dense_search(question, model, chunks, embeddings):
            print(format_hit(score, chunk))
