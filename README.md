# Physician Notetaker: Medical NLP Pipeline

## Overview

This project implements an NLP solution for medical transcription, summarization, sentiment analysis, and SOAP note generation.

## Files

- `medical_nlp_pipeline.py` : Main Python code.
- `requirements.txt` : List of packages to install.

## Setup

1. **Install Python 3.8+** (recommended).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_md
   ```
3. **Run the main script:**
   ```bash
   python medical_nlp_pipeline.py
   ```

4. **Customize:**  
   To analyze your own transcript, edit the `transcript` variable in `medical_nlp_pipeline.py`.

## Notes

- Uses spaCy for NER, YAKE for keyword extraction, and Huggingface Transformers for sentiment.
- For production, consider using domain-specific models (SciSpacy, BioBERT, MedBERT, etc.).