# AI Study Assistant

An AI-powered study assistant that helps students understand lecture PDFs, generate study materials, and ask questions about their documents through an interactive chatbot.

The application combines PDF text extraction, selective vision-based page understanding, retrieval-augmented generation (RAG), and conversational AI in a Streamlit interface.

## Features

### 1. Interactive AI Chatbot
- Supports multi-turn conversations with conversation history.
- Uses an LLM-based query router to distinguish between general questions, document-specific questions, and whole-document requests.
- Uses RAG to answer questions grounded in relevant document content.
- Supports PDF and image uploads.

### 2. One-Shot Study Material Generation
- Generates lecture summaries and question-and-answer content from uploaded PDFs.
- Supports user-selected generation modes, tasks, and focus areas.
- Includes page-level references to help users locate information in the source document.

### 3. Hybrid PDF Processing and RAG
- Extracts PDF text with **PyMuPDF** and optionally **pymupdf4llm**.
- Uses **Gemini Vision** selectively for pages that need visual understanding, such as diagrams, charts, image-heavy pages, and scanned or poorly extracted content.
- Splits extracted content into chunks using **RecursiveCharacterTextSplitter**.
- Creates embeddings and stores them in **FAISS** for semantic retrieval.
- Uses **Maximal Marginal Relevance (MMR)** retrieval to balance relevance and diversity in retrieved chunks.
- Applies caching and versioning to reuse previously processed documents and reduce repeated work.
- Uses parallel processing for supported embedding, vision, and generation tasks.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| User interface | Streamlit |
| LLM and vision | Google Gemini |
| PDF extraction | PyMuPDF, pymupdf4llm (optional) |
| RAG framework | LangChain |
| Text chunking | RecursiveCharacterTextSplitter |
| Embeddings | Google Generative AI embeddings |
| Vector store | FAISS |
| Data and image processing | Supporting Python libraries |

## How It Works

1. **Upload:** The user uploads a lecture PDF through the Streamlit application.
2. **Extract:** The pipeline extracts available text from PDF pages.
3. **Visual understanding:** Pages that appear to require visual interpretation are selectively processed with Gemini Vision.
4. **Chunk:** The extracted content is divided into overlapping text chunks.
5. **Index:** Chunks are embedded and stored in a FAISS vector index.
6. **Retrieve:** For document-specific questions, the retriever selects relevant chunks using MMR.
7. **Generate:** Gemini uses the retrieved context to generate a grounded response. The separate one-shot mode can generate summaries or Q&A content for the document.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

### 2. Create and activate a virtual environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the packages required by the project. The exact dependency list should match the imports in the source files.

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep `.env` out of version control. Do not commit API keys or other secrets.

## Run the Application

Start Streamlit using the project's main application file:

```bash
streamlit run <APP_ENTRY_FILE>.py
```

Replace `<APP_ENTRY_FILE>.py` with the actual Streamlit entry-point filename in your repository.

## Typical Usage

1. Launch the Streamlit application.
2. Upload a lecture PDF (or an image where supported by the chatbot).
3. Use the chatbot to ask general or document-specific questions.
4. Select a document-generation mode to create a lecture summary or question-and-answer material.
5. Review the generated response and its page references.

## Configuration

The application may expose configuration through environment variables and constants in the source code, including:
- Gemini API key and model settings.
- PDF processing and visual-page selection thresholds.
- Chunk size and overlap.
- Embedding and retrieval settings.
- Cache location and versioning.
- Parallel worker settings.

Check the source-code configuration before changing these values.

## Project Structure

The exact filenames may vary by repository version. A typical layout is:

```text
AI-Study-Assistant/
├── <app_entry_file>.py
├── chatbot.py
├── study.py
├── requirements.txt
├── .env.example
├── .gitignore
└── cache/                 # Generated locally; should not be committed
```

## Notes

- A valid Gemini API key is required for Gemini-powered features.
- Model availability, API quotas, and rate limits depend on the Google AI account and selected models.
- The cache is intended to avoid repeating expensive processing. Follow the project's cache-versioning logic when changing processing or embedding settings.
- Generated answers are AI-produced study support. Verify important information against the original lecture material.

## Future Improvements

Potential extensions include improved document parsing, additional model providers, richer study-material formats, and evaluation of answer quality and retrieval performance.

## License

Add a license if you intend to distribute or publish this project. Until a license is added, the repository does not explicitly grant reuse permissions.
