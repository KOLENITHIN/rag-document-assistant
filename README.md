# RAG Document Assistant

A web app that answers questions about an uploaded PDF and shows the text it used.

## How it works
1. Extracts text from the PDF with pypdf.
2. Splits it into 500-character chunks with a 100-character overlap.
3. Ranks the chunks against the question with TF-IDF keyword scoring.
4. Sends the top matches to an LLM (openai/gpt-oss-20b on Groq).
5. Shows the answer with its source chunks.

## Run it (Windows Command Prompt)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    set GROQ_API_KEY=your_key
    python app.py

Open http://127.0.0.1:5000

## Limitations
- Keyword search matches words, not meaning.
- Scanned (image-only) PDFs are not supported.
- One document at a time, for local single-user use.

## Next improvement
Embedding-based retrieval.
