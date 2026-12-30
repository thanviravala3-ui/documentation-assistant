# Technical Documentation Assistant

A citation-first retrieval-augmented assistant for the Python 3.13 standard library.

## Reproduce
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_rag.py
python evaluate.py
streamlit run app.py
```
The repository ships the pinned 286-document corpus from CPython v3.13.0 and its PSF license. Rebuild it with `python build_corpus.py`. Documents are chunked into 180-word windows with 35-word overlap. Local mode combines hashed TF-IDF vectors in FAISS with BM25 and source-title ranking. It shows extracts and citations; it does not fabricate a generative response.

## Cloud configuration (optional)
Upload `corpus.json.gz` to your S3 bucket and set CORPUS_BUCKET/CORPUS_KEY. Configure AWS credentials, region, and an allowed Bedrock chat model (BEDROCK_CHAT_MODEL; default Amazon Nova Lite). Enable Bedrock in the UI to produce a grounded answer with numbered sources. Optional Titan embedding mode (BEDROCK_EMBED_MODEL, default Titan Text Embeddings V2) invokes a paid model for each chunk; use deliberately.

Limit the execution identity to s3:GetObject on the single corpus key and bedrock:InvokeModel for the chosen model ARNs. No access keys are included. Cloud calls have not been executed in this repo's local test environment.

## Evaluation
50 manually specified questions with expected source IDs in questions.json. The baseline ranks by query term overlap; tuned retrieval adds BM25, vector similarity, and title weighting. Actual local run: **top-1 64% → 74%; top-5 88% → 96%** (5,612 chunks; FAISS). See evaluation.json for every query and ranking. This measures source retrieval, not answer accuracy, deployment performance, or an independent held-out evaluation. The corpus contains public documentation under the included license.

## Architecture
S3/local corpus → overlapping chunks → local hashed or Bedrock Titan embeddings → FAISS + lexical reranking → retrieved excerpts → optional Bedrock Converse → cited response.

This is a newly implemented independent portfolio project; no production or employer data.
