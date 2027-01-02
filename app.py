import base64
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter

from flask import Flask, render_template_string, request
from pypdf import PdfReader

API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
app = Flask(__name__)
chunks = []  # text of the uploaded file, kept in memory
file_name = ""

STOP_WORDS = {"a", "an", "the", "is", "are", "does", "do", "he", "she", "his",
              "her", "what", "which", "who", "of", "in", "to", "and", "has",
              "have", "know"}

PAGE = """
<!doctype html>
<title>RAG Document Assistant</title>
<body style="font-family:Arial;max-width:700px;margin:40px auto;padding:0 15px">
<h1>RAG Document Assistant</h1>
<form method="post" enctype="multipart/form-data">
  <p><input type="file" name="pdf" accept=".pdf,.jpg,.jpeg,.png">
  {% if file_name %}<br>Loaded: {{ file_name }}{% endif %}</p>
  <p><input name="question" placeholder="Ask a question" required
     style="width:75%;padding:8px">
  <button style="padding:8px 16px">Ask</button></p>
</form>
{% if answer %}<h3>Answer</h3>
<p style="white-space:pre-wrap">{{ answer }}</p>{% endif %}
{% if sources %}<h3>Sources</h3>
{% for number, text in sources %}
<details><summary>Chunk {{ number }}</summary><p>{{ text }}</p></details>
{% endfor %}{% endif %}
"""


def split_text(text, size=500, overlap=100):
    result = []
    for start in range(0, len(text), size - overlap):
        result.append(text[start:start + size])
    return result


def words(text):
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w.rstrip("s") for w in found if w not in STOP_WORDS]


def search(question, top=3):
    counts = [Counter(words(c)) for c in chunks]
    ranked = []
    for i, chunk_count in enumerate(counts):
        score = 0
        for w in set(words(question)):
            found_in = sum(1 for c in counts if w in c)
            if found_in:
                score += chunk_count[w] * math.log(1 + len(chunks) / found_in)
        ranked.append((score, i))
    ranked.sort(reverse=True)
    return [i for score, i in ranked[:top] if score > 0]


def call_groq(model, messages):
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps({"model": model, "messages": messages}).encode(),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "User-Agent": "rag-assistant/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()


def ask_llm(question, context):
    return call_groq("openai/gpt-oss-20b", [
        {"role": "system", "content":
            "Answer only from the context. If the answer is not there, "
            "say you could not find it in the document. Use plain text."},
        {"role": "user", "content":
            f"Context:\n{context}\n\nQuestion: {question}"},
    ])


def describe_image(data, kind="jpeg"):
    url = f"data:image/{kind};base64," + base64.b64encode(data).decode()
    return call_groq("qwen/qwen3.8-27b", [{"role": "user", "content": [
        {"type": "text", "text":
            "Write all text in this image, then describe it briefly."},
        {"type": "image_url", "image_url": {"url": url}},
    ]}])


def read_images(reader, limit=5):
    results = []
    for number, page in enumerate(reader.pages, 1):
        resources = page.get("/Resources", {})
        for ref in resources.get("/XObject", {}).values():
            item = ref.get_object()
            if item.get("/Subtype") != "/Image":
                continue
            if "/DCTDecode" not in str(item.get("/Filter")):
                continue  # only JPEG images
            data = item.get_data()
            if len(data) > 3_000_000 or len(results) >= limit:
                continue
            results.append(f"Image on page {number}: {describe_image(data)}")
    return results


def read_file(upload):
    name = upload.filename.lower()
    if name.endswith((".jpg", ".jpeg", ".png")):
        data = upload.read()
        if len(data) > 3_000_000:
            raise ValueError("Image is too big. Use one under 3 MB.")
        kind = "png" if name.endswith(".png") else "jpeg"
        return split_text("Image: " + describe_image(data, kind))
    reader = PdfReader(upload)
    text = "\n".join(p.extract_text() or "" for p in reader.pages)
    result = split_text(text.strip())
    for description in read_images(reader):
        result += split_text(description)
    return result


@app.route("/", methods=["GET", "POST"])
def home():
    global chunks, file_name
    answer, sources = "", []
    if request.method == "POST":
        try:
            upload = request.files.get("pdf")
            if upload and upload.filename:
                chunks, file_name = [], ""
                chunks = read_file(upload)
                file_name = upload.filename
            question = request.form["question"]
            if not chunks:
                answer = "Please upload a PDF or an image."
            else:
              if len(chunks) <= 8:
                  matches = list(range(len(chunks)))  # short file: use all
              else:
                  matches = search(question) or [0, 1, 2]
              context = "\n\n".join(chunks[i] for i in matches)
              answer = ask_llm(question, context)
              sources = [(i + 1, chunks[i]) for i in matches]
            
              
        except urllib.error.HTTPError as error:
            answer = f"API error {error.code}. Please try again or check your key."
        except Exception as error:
            answer = f"Something went wrong: {error}"
    return render_template_string(
        PAGE, answer=answer, sources=sources, file_name=file_name)


if __name__ == "__main__":
    if not API_KEY:
        raise SystemExit("GROQ_API_KEY is not set.")
    app.run()
