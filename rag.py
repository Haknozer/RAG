import json
import sys
import time

import requests

# Arama (retrieval) tarafı zaten embed.py'de hazır; burada sadece üretim (generation) var.
from embed import CHUNKS_FILE, chunk_to_text, dense_search, embed_chunks, load_chunks, load_model

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen3:4b-instruct"
TOP_K = 3
MIN_SCORE = 0.45  # bunun altındaki maddeler soruyla ilgisiz sayılır ("merhaba" ≈ 0.41 almıştı)
NUM_CTX = 4096    # en uzun prompt ~3000 token + 400 cevap sığıyor; büyütmek VRAM yiyor. Aşılırsa Ollama (0.40) isteği hata ile reddeder

# Structured output: Ollama bu şemaya uymayan token'ları üretim sırasında YASAKLAR
# (constrained decoding). Çıktı her zaman json.loads() ile okunabilir olur.
# Not: şema BİÇİMİ garanti eder, DOĞRULUĞU değil; model hâlâ yanlış bent yazabilir.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "cevap": {"type": "string"},
        "dayanak": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "madde": {"type": "integer"},
                    "gecici": {"type": "boolean"},  # Madde 1 ile Geçici Madde 1'i ayırmak için
                },
                # fıkra/bent alanlarını denedik ve kaldırdık: isteğe bağlıyken model hiç
                # doldurmadı, zorunluyken fıkra ile bendi karıştırdı. 4B model bu ayrımı
                # güvenilir yapamıyor; bent ayrıntısını kod verecek (bent düzeyinde parçalama).
                "required": ["madde", "gecici"],
            },
        },
    },
    "required": ["cevap", "dayanak"],
}

SYSTEM_PROMPT = """Sen Türk mevzuatı konusunda yardımcı bir asistansın.
Sana "### Madde N" veya "### Geçici Madde N" başlıklarıyla ayrılmış kanun maddeleri ve bir soru verilecek.

Cevabını JSON olarak ver:
- "cevap": soruyu 2-5 cümleyle, sade Türkçeyle cevapla. Metni kopyalama, kaynak metin kullanıcıya ayrıca gösterilecek.
- "dayanak": cevabın dayandığı maddelerin listesi. Her biri için "madde" (numara) ve "gecici" (Geçici Madde ise true).
  Sadece gerçekten dayandığın 1-3 maddeyi yaz, aynı maddeyi tekrarlama.

Kurallar:
- Sadece verilen maddelere dayan, kendi bilgini ekleme.
- Madde numarasını "###" başlığından al.
- Rakamları ve tutarları metinden aynen aktar.
- Bir hüküm "yasaktır" deyip ardından istisna sayıyorsa istisnaları da kısaca özetle.
- Listedeki her bendi oku, soruya en uygun bendi seç; ilk bende atlama.
- Soru maddelerden biriyle kısmen bile ilgiliyse cevap ver.
- Sadece hiçbir madde soruyla ilgili değilse cevap olarak "Bu soruya verilen maddelerde cevap bulamadım." yaz ve dayanak listesini boş bırak."""


# Doğrulayıcı şeması. Model önce sorunları yazsın, kararı SONRA versin (önce karar verip
# sonra haklı çıkarmasın). DİKKAT: Ollama alanları ALFABETİK sıraya diziyor, şemadaki sırayı
# değil. Bu yüzden isimler alfabede istediğimiz sırada: bulunan_ < dogru_ < duzeltilmis_
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "bulunan_sorunlar": {"type": "array", "items": {"type": "string"}},
        "dogru_mu": {"type": "boolean"},
        "duzeltilmis_cevap": {"type": "string"},
    },
    "required": ["bulunan_sorunlar", "dogru_mu", "duzeltilmis_cevap"],
}

VERIFY_PROMPT = """Sen titiz bir hukuk denetçisisin. Sana kanun maddeleri, bir soru ve bu soruya verilmiş bir cevap verilecek.
Cevabı maddelerle karşılaştır ve şunları ara:
- Maddelerde OLMAYAN bir bilgi (ezberden eklenmiş hüküm, süre, kurum adı).
- Yanlış aktarılmış rakam, tutar veya yanlış bende ait bilgi.
- Kendi içinde çelişki (örn. hem "zorunda değil" hem "zorunda" demek).
- Soruyla ilgisiz eklenmiş cümleler.

JSON olarak cevap ver:
- "bulunan_sorunlar": bulduğun her sorun için kısa bir cümle. Sorun yoksa boş liste.
- "dogru_mu": sorun listesi boşsa true, değilse false.
- "duzeltilmis_cevap": sorun varsa, sadece maddelere dayanan düzeltilmiş cevap (2-5 cümle). Sorun yoksa cevabı aynen yaz."""


def article_label(chunk):
    prefix = "Geçici Madde" if chunk["is_temporary"] else "Madde"
    return f"{prefix} {chunk['article_number']}"


def article_key(chunk):
    # Numara tek başına bir maddeyi tanımlamaz (Madde 1 ≠ Geçici Madde 1); çift kullanıyoruz.
    return (chunk["article_number"], chunk["is_temporary"])


def build_messages(question, hits):
    # Bulunan maddeleri modele "bağlam" olarak veriyoruz. RAG'in "Augmented" kısmı bu:
    # model cevabı ezberinden değil, önüne koyduğumuz metinden üretiyor.
    # Belirgin başlık: model hangi cümlenin hangi maddeye ait olduğunu karıştırmasın.
    context = "\n\n".join(f"### {article_label(chunk)}\n{chunk_to_text(chunk)}" for _, chunk in hits)
    user_content = f"Kanun maddeleri:\n{context}\n\nSoru: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def ask_llm(messages, llm_model=LLM_MODEL, schema=None, num_predict=400, repeat_penalty=None):
    payload = {
        "model": llm_model,
        "messages": messages,
        "stream": False,  # cevabı parça parça değil, tek seferde al
        "think": False,   # qwen3'ün "önce uzun uzun düşün" modunu kapatır (yavaşlatır)
        "options": {
            "num_ctx": NUM_CTX,
            # Rastgele seçim yok: her adımda en olası token. Ama TAM tekrarlanabilir DEĞİL:
            # GPU/CPU'ya bölünmüş hesapta küçük kayan nokta farkları farklı cevaba yol açabiliyor.
            "temperature": 0,
            "num_predict": num_predict,  # üst sınır: model döngüye girerse dakikalarca beklemeyelim
        },
    }
    if schema:
        payload["format"] = schema  # çıktıyı bu JSON şemasına zorla
    if repeat_penalty:
        # Az önce üretilmiş token'ların olasılığını düşürür; temperature 0'da küçük modelin
        # aynı cümleyi sonsuza kadar tekrarlamasını ("tekrar döngüsü") engeller.
        payload["options"]["repeat_penalty"] = repeat_penalty
    if llm_model.startswith("qwen3"):
        # Düşünen qwen3 "think": False'u yok saymıştı; "/no_think" komutunu da ekliyoruz.
        # Kopya alıyoruz ki dışarıdaki messages listesi değişmesin.
        messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + " /no_think"}]
        payload["messages"] = messages
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
    except requests.RequestException as e:
        return f"[LLM hatası: {e}]"
    data = response.json()
    print(f"  (modele giden token: {data.get('prompt_eval_count')}, sınır: {NUM_CTX})")
    return data["message"]["content"]


def parse_answer(content):
    # Şema kullanınca çıktı JSON olmalı. Yine de çökmemek için korumalı okuyoruz:
    # num_predict sınırına takılırsa JSON yarıda kesilebilir, LLM hatası da düz metin döner.
    try:
        result = json.loads(content)
        result.setdefault("dayanak", [])
        return result
    except json.JSONDecodeError:
        return {"cevap": content, "dayanak": [], "json_hatasi": True}


def answer(question, model, chunks, embeddings, llm_model=LLM_MODEL):
    hits = dense_search(question, model, chunks, embeddings, k=TOP_K)
    hits = [(score, chunk) for score, chunk in hits if score >= MIN_SCORE]
    if not hits:
        # İlgili madde yoksa LLM'i hiç çağırmıyoruz: hem hızlı, hem uydurma riski sıfır.
        return {"cevap": "Bu soru KVKK maddeleriyle ilgili görünmüyor.", "dayanak": []}, []
    content = ask_llm(build_messages(question, hits), llm_model, schema=ANSWER_SCHEMA)
    return parse_answer(content), hits


def verify(question, result, hits, llm_model=LLM_MODEL):
    # İkinci LLM çağrısı: aynı model, bu sefer "hakem" rolünde. Üretici ile AYNI maddeleri
    # görüyor; yalnız dayanak maddesini verseydik, yanlış maddeye dayanan cevabı onaylayabilirdi.
    context = "\n\n".join(f"### {article_label(chunk)}\n{chunk_to_text(chunk)}" for _, chunk in hits)
    messages = [
        {"role": "system", "content": VERIFY_PROMPT},
        {"role": "user", "content": f"Kanun maddeleri:\n{context}\n\nSoru: {question}\n\nDenetlenecek cevap: {result['cevap']}"},
    ]
    # 500 token: sorun listesi + düzeltilmiş cevap için. Prompt ~3500 olunca 4096'ya ancak sığar.
    # repeat_penalty sadece burada: ilk denemede 7 doğrulamanın 4'ü tekrar döngüsüyle bozuldu.
    verdict = parse_answer(ask_llm(messages, llm_model, schema=VERIFY_SCHEMA, num_predict=500, repeat_penalty=1.15))
    if verdict.get("json_hatasi") or "dogru_mu" not in verdict:
        # Doğrulayıcı bozuk çıktı verdiyse ilk cevabı koru; doğrulamanın başarısız olduğunu işaretle.
        return {"bulunan_sorunlar": ["(doğrulayıcı geçerli JSON üretemedi)"], "dogru_mu": None,
                "duzeltilmis_cevap": result["cevap"]}
    return verdict


def answer_with_verification(question, model, chunks, embeddings, llm_model=LLM_MODEL):
    result, hits = answer(question, model, chunks, embeddings, llm_model)
    if not hits:
        return result, None, hits  # LLM hiç çağrılmadıysa doğrulanacak bir şey yok
    verdict = verify(question, result, hits, llm_model)
    final = dict(result)  # dayanak listesi aynı kalır; sadece cevap metni değişebilir
    if verdict["dogru_mu"] is False:
        final["cevap"] = verdict["duzeltilmis_cevap"]
    return final, verdict, hits


def format_citation(d):
    # {"madde": 18, "gecici": false, "fikra": 1, "bent": "b"} → "Madde 18/1-b"
    text = f"{'Geçici Madde' if d.get('gecici') else 'Madde'} {d.get('madde')}"
    if d.get("fikra"):
        text += f"/{d['fikra']}"
        if d.get("bent"):
            text += f"-{d['bent']}"
    return text


def format_result(result):
    # Sonucu insanın okuyacağı metne çevirir (evaluate.py de bunu kullanıyor).
    citations = ", ".join(format_citation(d) for d in result["dayanak"]) or "-"
    warning = "\n(⚠ Model geçerli JSON üretemedi, ham çıktı gösteriliyor)" if result.get("json_hatasi") else ""
    return f"Cevap: {result['cevap']}\nDayanak: {citations}{warning}"


def show_sources(result, hits, max_chars=300):
    # Kaynak metni modele kopyalatmıyoruz; dosyadan biz basıyoruz → her zaman birebir doğru.
    given = {article_key(chunk): chunk for _, chunk in hits}
    shown = set()
    for d in result["dayanak"]:
        key = (d.get("madde"), bool(d.get("gecici")))
        if key in shown:
            continue  # aynı maddenin farklı bentleri: metni bir kez göster
        shown.add(key)
        if key not in given:
            # Modele vermediğimiz bir maddeye dayandığını söylüyorsa ezberden/uydurma konuşuyor.
            print(f"  ⚠ UYARI: Model {format_citation(d)}'e dayandığını söylüyor ama bu madde ona verilmedi!")
            continue
        chunk = given[key]
        content = chunk["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + " ..."
        print(f"  📄 {article_label(chunk)} - {chunk['title']}:\n     {content.replace(chr(10), ' ')}")


if __name__ == "__main__":
    chunks = load_chunks(CHUNKS_FILE)
    model = load_model()
    embeddings = embed_chunks(model, chunks)

    questions = [
        "Açık rıza nedir?",
        "Hassas verileri nasıl işleyebilirim?",
        "Kişisel verileri yurt dışına gönderebilir miyim?",
        "Verilerim sızdırılırsa şirkete ne ceza verilir?",
        "merhaba",
    ]
    # Komut satırından model seçimi: python rag.py qwen3:4b-instruct qwen2.5:7b
    # Hiç model verilmezse LLM_MODEL kullanılır.
    llm_models = sys.argv[1:] or [LLM_MODEL]
    for llm_model in llm_models:
        print(f"\n################ MODEL: {llm_model} ################")
        for question in questions:
            print(f"\n=== Soru: {question}")
            start = time.time()
            result, verdict, hits = answer_with_verification(question, model, chunks, embeddings, llm_model)
            sources = ", ".join(f"{article_label(c)} ({s:.2f})" for s, c in hits)
            print(f"  Kaynaklar: {sources or '-'}")
            print(f"  Süre: {time.time() - start:.1f} sn")
            print(format_result(result))
            if verdict and verdict["bulunan_sorunlar"]:
                print("  ⚠ Doğrulayıcının bulduğu sorunlar (cevap düzeltildi):")
                for s in verdict["bulunan_sorunlar"]:
                    print(f"    - {s}")
            if hits:
                print("  --- Kaynak metin (koddan) ---")
                show_sources(result, hits)
