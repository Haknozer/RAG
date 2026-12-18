import json
import os
import sys
import time
from datetime import datetime

from embed import CHUNKS_FILE, dense_search, embed_chunks, load_chunks, load_model
from rag import LLM_MODEL, MIN_SCORE, TOP_K, answer, format_result, verify

QUESTIONS_FILE = "data/eval/kvkk_questions.json"
RESULTS_FOLDER = "data/eval/results"


def turkish_lower(text):
    # embed.py'deki tokenize ile aynı sorun: "I".lower() → "i" olur, Türkçede "ı" olmalı.
    return text.replace("I", "ı").replace("İ", "i").lower()


def check_retrieval(question, item, model, chunks, embeddings):
    # Aramayı eşikten ÖNCE ölçüyoruz: arama doğru maddeyi buldu mu, ayrı bir soru.
    hits = dense_search(question, model, chunks, embeddings, k=TOP_K)
    found = [c["article_number"] for _, c in hits if not c["is_temporary"]]
    # recall@k: beklenen maddelerden EN AZ BİRİ ilk k sonuçta mı?
    ok = any(n in found for n in item["beklenen_madde"])
    below_threshold = all(score < MIN_SCORE for score, _ in hits)
    return ok, found, below_threshold


def check_answer(text, item):
    # Kaba ama kesin ölçü: ifade cevapta birebir geçiyor mu? (büyük/küçük harf duyarsız)
    lowered = turkish_lower(text)
    missing = [s for s in item["cevapta_olmali"] if turkish_lower(s) not in lowered]
    forbidden = [s for s in item["cevapta_olmamali"] if turkish_lower(s) in lowered]
    return not missing and not forbidden, missing, forbidden


def evaluate(llm_model, model, chunks, embeddings, items):
    results = []
    for i, item in enumerate(items, 1):
        question = item["soru"]
        ret_ok, found, below = check_retrieval(question, item, model, chunks, embeddings)

        start = time.time()
        result, hits = answer(question, model, chunks, embeddings, llm_model)
        text = format_result(result)  # kontroller cevap + dayanak metni üzerinde çalışır
        elapsed = time.time() - start
        ans_ok, missing, forbidden = check_answer(text, item)

        # Doğrulama: aynı cevabı hakeme ver, düzeltilmiş hâlini AYRICA puanla.
        # İkisini yan yana ölçüyoruz ki doğrulayıcının iyileştirip mi bozduğunu mu görelim.
        verdict, v_text, v_ok, v_elapsed = None, text, ans_ok, 0.0
        if hits:
            v_start = time.time()
            verdict = verify(question, result, hits, llm_model)
            v_elapsed = time.time() - v_start
            if verdict["dogru_mu"] is False:
                v_text = format_result({**result, "cevap": verdict["duzeltilmis_cevap"]})
                v_ok, _, _ = check_answer(v_text, item)

        print(f"\n[{i}] {question}")
        print(f"  Arama : {'✓' if ret_ok else '✗'}  bulunan={found} beklenen={item['beklenen_madde']}"
              + ("  (hepsi eşik altında!)" if below else ""))
        print(f"  İlk cevap       : {'✓' if ans_ok else '✗'}  ({elapsed:.0f} sn)"
              + (f"  eksik={missing}" if missing else "") + (f"  yasak={forbidden}" if forbidden else ""))
        print("    " + text.strip().replace("\n", "\n    "))
        if verdict:
            print(f"  Doğrulanmış     : {'✓' if v_ok else '✗'}  (+{v_elapsed:.0f} sn)  karar={verdict['dogru_mu']}")
            for s in verdict["bulunan_sorunlar"]:
                print(f"    ⚠ {s}")
            if verdict["dogru_mu"] is False:
                print("    → " + v_text.strip().replace("\n", "\n      "))

        results.append({"soru": question, "arama_ok": ret_ok, "bulunan": found,
                        "cevap_ok": ans_ok, "eksik": missing, "yasak": forbidden,
                        "sure_sn": round(elapsed, 1), "cevap": text,
                        "dogrulama_karari": verdict["dogru_mu"] if verdict else None,
                        "dogrulama_sorunlari": verdict["bulunan_sorunlar"] if verdict else [],
                        "dogrulanmis_ok": v_ok, "dogrulanmis_cevap": v_text,
                        "dogrulama_sure_sn": round(v_elapsed, 1)})
    return results


def save_results(llm_model, results):
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(RESULTS_FOLDER, f"{stamp}_{llm_model.replace(':', '-')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": llm_model, "tarih": stamp, "sonuclar": results}, f, ensure_ascii=False, indent=2)
    return path


if __name__ == "__main__":
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        items = json.load(f)
    chunks = load_chunks(CHUNKS_FILE)
    model = load_model()
    embeddings = embed_chunks(model, chunks)

    for llm_model in sys.argv[1:] or [LLM_MODEL]:
        print(f"\n################ MODEL: {llm_model} ################")
        results = evaluate(llm_model, model, chunks, embeddings, items)
        n = len(results)
        print(f"\n===== ÖZET ({llm_model}) =====")
        print(f"  Arama doğru : {sum(r['arama_ok'] for r in results)}/{n}")
        print(f"  İlk cevap doğru        : {sum(r['cevap_ok'] for r in results)}/{n}")
        print(f"  Doğrulanmış cevap doğru: {sum(r['dogrulanmis_ok'] for r in results)}/{n}")
        print(f"  Doğrulayıcı 'hatalı' dedi: {sum(r['dogrulama_karari'] is False for r in results)}/{n}")
        print(f"  Ort. süre: {sum(r['sure_sn'] for r in results) / n:.0f} sn"
              f" + doğrulama {sum(r['dogrulama_sure_sn'] for r in results) / n:.0f} sn")
        print(f"  Kaydedildi  : {save_results(llm_model, results)}")
