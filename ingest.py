import requests
import os
from pypdf import PdfReader
import re
import json

### DEFINATION OF VARIABLES ###

raw_folder_name = "data/raw"
processed_folder_name = "data/processed"
url = "https://www.mevzuat.gov.tr/MevzuatMetin/1.5.6698.pdf"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
PATTERN = r"^[ \t]*(GEÇİCİ\s+)?MADDE\s+(\d+)\s*[-–—]"


def create_folder(folder_name):
    os.makedirs(folder_name, exist_ok=True)


def download_file(url, folder_name, user_agent=USER_AGENT):
    create_folder(folder_name)
    
    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": user_agent})
        
        
        if response.status_code != 200:
            print(f"Failed to download file. Status code: {response.status_code}")
            return False
        elif "application/pdf" not in response.headers.get("Content-Type", "").lower():
            print(f"Failed to download file. Content-Type is not PDF: {response.headers.get('Content-Type')}")
            return False
        else:
            file_path = os.path.join(folder_name, url.split("/")[-1])
            with open(file_path, "wb") as f:
                f.write(response.content)
            print(f"File downloaded successfully: {file_path}")
            return file_path

    except requests.RequestException as e:
        print(f"Error occurred while fetching the URL: {e}")
        return False


def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def save_text_to_file(text, output_file):
    folder = os.path.dirname(output_file)
    if folder:
        create_folder(folder)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Text extracted and saved to: {output_file}")
    return output_file



def split_trailing_headers(chunk):
    # Parçanın sonundaki başlık satırlarını ayırır; bunlar bir sonraki maddeye aittir.
    lines = chunk.rstrip().split("\n")
    headers = []
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        check = last.rstrip("0123456789 ")  # dipnot rakamlarını yok say
        if check and check[-1] in ".,;:)":
            break
        headers.insert(0, last)
        lines.pop()
    return "\n".join(lines).rstrip(), headers


def split_by_article(text):
    chunks = []

    index = text.find("(I) SAYILI CETVEL")
    if index != -1:
        text = text[:index].strip()
    else:
        print("Uyarı: cetvel başlangıcı bulunamadı, metnin tamamı kullanılıyor.")

    matches = list(re.finditer(PATTERN, text, re.MULTILINE))

    # İlk maddenin başlığı ve bölümü, ilk eşleşmeden önceki metnin sonunda duruyor
    _, pending_headers = split_trailing_headers(text[:matches[0].start()])
    current_chapter = None

    for i, match in enumerate(matches):
        end_index = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body, next_headers = split_trailing_headers(text[match.start():end_index])

        headers = pending_headers
        if len(headers) >= 2 and headers[0].endswith("BÖLÜM"):
            current_chapter = f"{headers[0]} - {headers[1]}"
            headers = headers[2:]

        chunks.append({
            "article_number": int(match.group(2)),
            "is_temporary": bool(match.group(1)),
            "chapter": current_chapter,
            "title": headers[-1] if headers else None,
            "content": body,
        })
        pending_headers = next_headers

    return chunks


def save_chunks_to_json(chunks, output_file):
    folder = os.path.dirname(output_file)
    if folder:
        create_folder(folder)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"{len(chunks)} chunks saved to: {output_file}")


if __name__ == "__main__":
    download_file_path = download_file(url, raw_folder_name)
    if download_file_path:
        text = extract_text_from_pdf(download_file_path)

        name, _ = os.path.splitext(os.path.basename(download_file_path))
        save_text_to_file(text, os.path.join(processed_folder_name, name + ".txt"))

        articles = split_by_article(text)
        save_chunks_to_json(articles, os.path.join(processed_folder_name, name + "_chunks.json"))