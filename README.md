# Ollama-PDF-Summaries
An asynchronous PDF processing pipeline that utilizes Local LLMs for heuristic urgency scoring and extractive summarization.

## Technical Stack
Inference Engine: Ollama

Model: llama3.1:8b

Frontend Framework: Streamlit

Language: Python 3.13.0

## System Requirements
CPU/GPU:	8GB+ VRAM recommended for llama3.1:8b
Python:	Version 3.13.0

## Installation & Setup
Clone the Repository
```bash
git clone https://github.com/FA2500/ollama-pdf-summaries.git
cd ollama-pdf-summaries

```

Initialize Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

Install dependencies
```bash
pip install -r requirements.txt
```

Pull local model (choose any model, recommended llama3.1:8b)
```bash
ollama pull llama3.1:8b
```

## Execution Flow
1. CLI Processing

To execute the summarization logic via the terminal (back-end processing):

```bash
python index.py
```

2. Web Interface

To launch the interactive dashboard for urgency visualization:

```bash
streamlit run dashboard.py
```

## Features
Urgency Heuristics: Uses prompt to classify document priority (Low/Medium/High) based on keywords and deadlines.

Contextual Summarization: Generates concise summaries while maintaining structural integrity of the source document.

Local Inference: All data remains on-premises; no external API calls to cloud AI required.