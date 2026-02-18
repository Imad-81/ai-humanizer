# AI Humanizer

A robust automation pipeline designed to rewrite AI-generated text into a natural, academic, and professional human-like style. Optimized for use with local LLMs (like Mistral-7B) via LM Studio.

## Features

- **Human-Centric Rewriting:** Transforms robotic prose into text with natural human variation, rhythm, and tone.
- **Academic Precision:** Maintains a formal, professional tone suitable for academic and research contexts.
- **Content Integrity:** Strictly preserves all facts, numbers, dates, and technical terms.
- **Chunk-Based Processing:** Automatically handles long documents by splitting them into manageable chunks.
- **Detector Resistance:** Specifically designed to avoid common hallmarks of AI-generated content.
- **LM Studio Integration:** Connects seamlessly to LM Studio's local API.

## Project Structure

- `main.py`: The primary automation pipeline.
- `/inputs`: Place your `.txt` files here for processing.
- `/outputs`: Humanized files are saved here.
- `/failed`: Files that require manual review are moved here if validation fails.
- `humanizer_log.txt`: Detailed logs of the humanization process.

## Setup

1.  **Prerequisites:**
    - Python 3.9+
    - [LM Studio](https://lmstudio.ai/) running with a compatible model (e.g., Mistral-7B Instruct).

2.  **Install Dependencies:**
    ```bash
    pip install requests regex nltk textstat
    ```

3.  **Configuration:**
    Update `LMSTUDIO_API_URL` and `MODEL` in `main.py` if your local setup differs from the defaults:
    ```python
    LMSTUDIO_API_URL = "http://127.0.0.1:11434"
    MODEL = "mistralai/mistral-7b-instruct-v0.3"
    ```

## Usage

1.  Place text files in the `inputs/` directory.
2.  Run the pipeline:
    ```bash
    python main.py
    ```
3.  Check the `outputs/` directory for the humanized results.

## Requirements

- `requests`
- `regex`
- `nltk` (optional, fallback included)
- `textstat` (for readability metrics)

---
*Created by Antigravity AI*
