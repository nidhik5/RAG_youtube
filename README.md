# RAG_youtube
# YouTube Video RAG

A retrieval-augmented generation (RAG) pipeline that lets you ask questions about the content of a YouTube video and get answers grounded strictly in its transcript.

Instead of relying on an LLM's general knowledge (and risking hallucination), this project retrieves the most relevant transcript chunks for a given question and passes them as context to the model, so answers are traceable back to what was actually said in the video.

## How it works

1. **Transcript extraction** — Pulls the transcript for a given YouTube video ID using `youtube-transcript-api`.
2. **Chunking** — Splits the transcript into overlapping chunks (`RecursiveCharacterTextSplitter`, chunk size 1000, overlap 200) to preserve context across boundaries.
3. **Embedding** — Encodes each chunk using the `sentence-transformers/all-MiniLM-L12-v2` model via HuggingFace.
4. **Vector storage & retrieval** — Indexes embeddings in a FAISS vector store and retrieves the top-k most similar chunks (`k=4`) for a given query using similarity search.
5. **Grounded generation** — Combines the retrieved chunks into a context block and passes it, along with the question, to a prompt template that instructs the LLM to answer **only** from the provided context.
6. **LLM inference** — Sends the final prompt to `mistralai/Mistral-7B-Instruct-v0.2` via HuggingFace's `InferenceClient` for the generated answer.
7. **Composable chain** — The retrieval → formatting → prompting → generation → parsing steps are wired together as a single LangChain Runnable chain (`RunnableParallel` / `RunnableLambda` / `StrOutputParser`), so the whole pipeline can be invoked end-to-end with `chain.invoke(question)`.

## Tech stack

- [LangChain](https://python.langchain.com/) — text splitting, prompt templates, Runnable chain composition
- [FAISS](https://github.com/facebookresearch/faiss) — vector similarity search
- [HuggingFace `sentence-transformers`](https://www.sbert.net/) — embeddings (`all-MiniLM-L12-v2`)
- [HuggingFace Inference API](https://huggingface.co/docs/api-inference/) — LLM inference (`Mistral-7B-Instruct-v0.2`)
- [`youtube-transcript-api`](https://pypi.org/project/youtube-transcript-api/) — transcript extraction

## Setup

```bash
pip install youtube-transcript-api langchain-community langchain-huggingface faiss-cpu tiktoken python-dotenv huggingface_hub
```

Create a `.env` file in the project root with your HuggingFace API token (never commit this file):

```
HF_TOKEN=your_huggingface_token_here
```

## Usage

```python
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

video_id = "your_video_id_here"  # the ID from the YouTube URL, not the full link

client = InferenceClient(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    token=os.getenv("HF_TOKEN"),
)

# Run the pipeline
answer = main_chain.invoke("What is this video about?")
print(answer)
```

## Example queries

- "Can you summarize the video?"
- "Is [topic] discussed in this video? If yes, what was said?"
- "Who is [person mentioned in the video]?"

If a question can't be answered from the transcript, the model is instructed to say it doesn't know rather than guessing.

## Notes & limitations

- Only works for videos with available captions/transcripts (auto-generated or manual). Videos with captions disabled will raise a `TranscriptsDisabled` error.
- Answer quality depends on transcript quality — auto-generated captions can contain errors that propagate into retrieval and generation.
- Currently single-video scoped; each run builds a fresh vector store for one `video_id`.

## Security

API tokens should always be loaded from environment variables (e.g., via `python-dotenv`) rather than hardcoded in source files or notebooks. Add `.env` to `.gitignore` before pushing to a public repository.

## Possible extensions

- Multi-video indexing to support cross-video Q&A
- Swap in a locally hosted LLM to remove API dependency
- Add timestamp citations so answers link back to the exact moment in the video
- Support playlists or channel-level ingestion
