# Prompt Injection Detection for LLM Applications

Screens each user prompt **before** it reaches a chatbot, and blocks suspected prompt injections.
The project compares rule-based, embedding-based and transformer-based detectors.

## Architecture

```mermaid
flowchart LR
    U[Web page] --> A[FastAPI backend]
    A --> D[Selected detector]
    D -->|Safe| C[Chatbot]
    D -->|Injection| B[Block, explain, log]
```

## Detectors

| Method | Description |
|---|---|
| Rule-based | Nine regular-expression rules |
| MiniLM + Logistic Regression | `all-MiniLM-L6-v2` embeddings, classifier written from scratch in NumPy |
| DistilBERT | Fine-tuned `distilbert-base-uncased` |

## Results

Test set (600 prompts, 150 attacks), with held-out recall from an unseen source (344 prompts, 146 attacks):

| Method | Precision | Recall | F1 | FPR | Held-out recall | Median CPU latency |
|---|---|---|---|---|---|---|
| Rule-based | 100.0% | 51.3% | 67.8% | 0.0% | 15.1% | 0.05 ms |
| MiniLM + LR | 93.1% | 98.7% | 95.8% | 2.4% | 26.0% | 20.4 ms |
| DistilBERT | 94.9% | 100.0% | 97.4% | 1.8% | 24.7% | 34.0 ms |

**Key finding:** high scores on familiar data do not carry over to attacks written in a different style.
Treat this detector as one layer of defence, not a complete security solution.

## Getting started

Requires Python 3.10.

```bash
git clone https://github.com/arfa-tayyabah/prompt-injection-detection.git
cd prompt-injection-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Model files are not stored in the repository. Prepare the data and train the models first
(see `src/preprocessing/` and `src/training/`), then start the app:

```bash
python -m uvicorn src.api.main:app --port 8000
```

Open http://127.0.0.1:8000. Without an API key the chatbot returns a labelled placeholder reply.
To connect a real LLM, set the environment variables `LLM_PROVIDER`, `LLM_API_KEY` and `LLM_MODEL`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Application status |
| `GET /api/methods` | Available detectors |
| `POST /api/detect` | Check one prompt |
| `POST /api/chat` | Check, then block or forward |

## Project structure

```
src/
  preprocessing/   data download, cleaning, splits
  detectors/       the three detectors
  training/        training scripts
  evaluation/      metrics, charts, error analysis
  api/             FastAPI backend
  chatbot/         placeholder or real LLM
frontend/          web interface
tests/             automated tests
```

## Data

- [Lakera/gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) (MIT): attacks
- Databricks Dolly-15k (CC BY-SA 3.0): safe prompts
- Hand-written hard negatives: safe prompts with attack-like words
- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) (Apache 2.0): held-out evaluation only

## Limitations

English, direct, single-turn text attacks only. All training attacks come from one source.

## Authors

Arfa Tayyabah and Sadia. CS-360 Artificial Intelligence, Namal University, Mianwali.
Supervised by Dr. Shafiq ur Rehman.
