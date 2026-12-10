# Smart Command & Control NLP Dispatch Engine (999 / 901)

An end-to-end Computational Linguistics and Speech-to-Dispatch triage system modeled on UAE Command & Control Centre (999 Emergency / 901 Non-Emergency) operations, built with Python, Streamlit, NLTK, and Scikit-Learn.

## Key Features
- **Live Speech-to-Text & Scenario Simulation:** Captures live microphone audio or raw unpunctuated text transcripts for real-time triage.
- **Hybrid Statistical & Symbolic Triage:** Combines a TF-IDF (1–2 n-gram) and Cosine-Distance K-Nearest Neighbors (KNN) classifier with deterministic Porter-Stemmed severity escalation to eliminate Out-of-Vocabulary (OOV) zero-vector tie-breaks and multi-intent masking.
- **6-Tier Inter-Agency Routing:**
  - **Priority 1 (Code Red — 999):** Life-threatening medical, fire, or violent emergencies
  - **Priority 2 (Code Amber — 999):** Urgent field patrol (fights, burglaries, traffic crashes)
  - **Priority 3 (Code Yellow — 901):** Non-emergency tourist & citizen inquiries
  - **Priority 4 (Code White):** Internal command briefings & shift minutes
  - **Priority 5 (Code Blue):** Municipal & utility transfers (DEWA / Municipality)
  - **Priority 6 (Code Black):** Cross-emirate jurisdiction transfers
- **Syntactic Action & Telemetry Extraction:** Uses Context-Free Grammar (CFG) chunking with state-of-being verb filtering to separate caller demands from system dispatch protocols, alongside MaxEnt Named Entity Recognition (NER), UAE geo-entity boosting, and Regex extraction for `+971` phone numbers and patrol unit IDs.
- **Automated CAD Synthesis:** Generates structured Computer-Aided Dispatch (CAD) logs with morphological inspection (Porter Stemmer vs. WordNet Lemmatizer).

## Local Setup & Execution

```bash
git clone [https://github.com/jooeeIII/smart-cad-nlp-dispatch.git](https://github.com/jooeeIII/smart-cad-nlp-dispatch.git)
cd smart-cad-nlp-dispatch
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
