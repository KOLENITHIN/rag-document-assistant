# RAG Document Assistant
A web app that answers questions about an uploaded PDF or image (JPG/PNG) and shows the text it used. It can also read JPEG images inside a PDF using a Groq vision model.

## How it works
1. Accepts a PDF, JPG or PNG file.
2. For PDFs, extracts the text with pypdf.
3. Reads images using a Groq vision model (qwen/qwen3.8-27b), which writes out their text and describes them.
4. Splits all the text into 500-character chunks with a 100-character overlap.
5. Ranks the chunks against the question with TF-IDF style keyword scoring. If nothing matches, it uses the first three chunks.
6. Sends the selected chunks to an LLM (openai/gpt-oss-20b on Groq).
7. Shows the answer with its source chunks.

## How to Run (Windows Command Prompt)

You need Python 3 and a free [Groq API key](https://console.groq.com/keys).

### 1. Download the project
Click **Code → Download ZIP** on GitHub and extract it, or use Git:

```
git clone https://github.com/KOLENITHIN/rag-document-assistant.git
```

### 2. Open the project folder
If you downloaded the ZIP, the folder is named `rag-document-assistant-main`.

```
cd rag-document-assistant
```

### 3. Create and activate a virtual environment
```
python -m venv venv
venv\Scripts\activate
```

### 4. Install the requirements
```
python -m pip install -r requirements.txt
```

### 5. Set your Groq API key
```
set GROQ_API_KEY=your_key
```

### 6. Run the app
```
python app.py
```

Then open http://127.0.0.1:5000 in your browser.
```

Open http://127.0.0.1:5000 in your browser, upload a PDF or image, and ask a question.

Press **Ctrl + C** to stop the app.

### Limitations:
- Inside PDFs, only JPEG images are read (up to 5 per file).
- Images larger than 3 MB are not supported.
- Keyword search can miss words with similar meanings.
- Images and the selected text are sent to Groq, so avoid uploading private documents.

## Next improvement
Embedding-based retrieval.
