import streamlit as st
import speech_recognition as sr
import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, ne_chunk, RegexpParser
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Police — Command & Control NLP Dispatch", 
    layout="wide", 
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main { background-color: #080d14; color: #e2e8f0; }
    h1, h2, h3, h4 { font-family: 'Inter', sans-serif; font-weight: 700; color: #ffffff; }
    .stMetric { background-color: #0f1724; padding: 12px; border-radius: 8px; border: 1px solid #1e293b; }
    .report-box { background-color: #05080c; border: 1px solid #1e293b; border-radius: 6px; padding: 16px; font-family: 'Courier New', monospace; font-size: 0.95em; color: #f8fafc; white-space: pre-wrap; word-wrap: break-word;}
    </style>
""", unsafe_allow_html=True)

st.title("Police — General Department of Operations")
st.caption("Automated Telemetry Triage, Entity Isolation, and CAD Incident Synthesis Engine (NLTK & Scikit-Learn).")

# --- 1. ENSURE NLTK MODELS ARE READY ---
for res in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger_eng', 'maxent_ne_chunker', 'maxent_ne_chunker_tab', 'words', 'wordnet', 'omw-1.4']:
    try:
        nltk.data.find(res)
    except LookupError:
        nltk.download(res, quiet=True)

# --- 2. EXPANDED MULTI-TIER DUBAI PUBLIC SAFETY & TOURIST CORPUS ---
HISTORICAL_INCIDENTS = [
    # TIER 1: CODE RED (999)
    ("elderly individual collapsed unresponsive severe cardiac arrest no pulse CPR in progress", "Priority 1: Code Red - Life Threatening (999)"),
    ("massive multi vehicle collision on Sheikh Zayed Road fuel leaking passenger trapped unconscious", "Priority 1: Code Red - Life Threatening (999)"),
    ("active structural building fire people screaming on third floor smoke inhalation urgent rescue required", "Priority 1: Code Red - Life Threatening (999)"),
    ("pedestrian struck by speeding vehicle heavy arterial bleeding head trauma ambulance dispatch immediate", "Priority 1: Code Red - Life Threatening (999)"),
    ("armed robbery at currency exchange assault weapon spotted security guard injured critical priority", "Priority 1: Code Red - Life Threatening (999)"),
    
    # TIER 2: CODE AMBER (999)
    ("burglary in progress suspect broke through villa window currently inside property searching rooms", "Priority 2: Code Amber - Urgent Field Patrol (999)"),
    ("physical altercation brawl outside lounge multiple individuals fighting security perimeter requested", "Priority 2: Code Amber - Urgent Field Patrol (999)"),
    ("reckless speeding vehicle driving against flow of traffic on Al Khail Road danger to motorists", "Priority 2: Code Amber - Urgent Field Patrol (999)"),
    ("suspicious unattended bag abandoned near metro station platform security inspection required", "Priority 2: Code Amber - Urgent Field Patrol (999)"),
    ("minor car crash rear ended vehicle at traffic light no injuries requesting police report", "Priority 2: Code Amber - Urgent Field Patrol (999)"),
    
    # TIER 3: CODE YELLOW (901)
    ("tourist asking for directions to Yas Waterworld theme park amusement rides and ticketing office", "Priority 3: Code Yellow - Non-Emergency / Tourist (901)"),
    ("where is the Dalma Mall located how can i navigate to the shopping center", "Priority 3: Code Yellow - Non-Emergency / Tourist (901)"),
    ("lost wallet containing Emirates ID driver license and credit cards misplaced at shopping center", "Priority 3: Code Yellow - Non-Emergency / Tourist (901)"),
    
    # TIER 4: CODE WHITE (Internal)
    ("command debriefing shift handover meeting officers completed daily patrol logbook and inspection", "Priority 4: Code White - Internal Operations / Minutes"),
    
    # `TIER 5: CODE BLUE - MUNICIPAL & UTILITIES
    ("from past three days there is no tap water coming in my bathroom plumbing issue", "Priority 5: Code Blue - Utility & Municipal Services"),
    ("power outage in residential building electricity is completely cut off in my house", "Priority 5: Code Blue - Utility & Municipal Services")
]

incident_texts, incident_labels = zip(*HISTORICAL_INCIDENTS)

@st.cache_resource
def init_engine():
    bow = CountVectorizer(stop_words='english')
    bow.fit(incident_texts)
    
    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
    X_tfidf = tfidf.fit_transform(incident_texts)
    
    knn = KNeighborsClassifier(n_neighbors=1, metric='cosine')
    knn.fit(X_tfidf, incident_labels)
    return bow, tfidf, knn

bow_vectorizer, tfidf_vectorizer, knn_matcher = init_engine()

def get_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('N'): return wordnet.NOUN
    elif tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN

# --- 3. MASTER COMPUTATIONAL LINGUISTICS PIPELINE ---
def process_police_transcript(raw_text):
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    # Regex Telemetry
    phone_pattern = r'\b(?:\+971|00971|0)?(?:5[0124568]|2|3|4|6|7|9)\d{7}\b|\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'
    unit_pattern = r'\b(?:Patrol|Squad|Unit|Car|Rescue|Ambulance)[-\s]?\d+\b'
    time_pattern = r'\b\d{1,2}:\d{2}(?:\s?[APap][Mm])?\b'

    detected_phones = re.findall(phone_pattern, raw_text, re.IGNORECASE)
    detected_units = re.findall(unit_pattern, raw_text, re.IGNORECASE)
    detected_times = re.findall(time_pattern, raw_text)

    # Tokenization & POS Tagging
    sentences = sent_tokenize(raw_text)
    tokens = word_tokenize(raw_text)
    pos_tags = pos_tag(tokens)

    morphology = [{"Token": w, "Stem": stemmer.stem(w), "Lemma": lemmatizer.lemmatize(w.lower(), pos=get_wordnet_pos(t)), "POS": t} for w, t in pos_tags[:15] if w.isalpha()]

    # Vector Space & KNN
    test_bow = bow_vectorizer.transform([raw_text])
    test_tfidf = tfidf_vectorizer.transform([raw_text])
    
    distances, neighbor_indices = knn_matcher.kneighbors(test_tfidf)
    best_similarity = 1.0 - distances[0][0]
    base_knn_prediction = knn_matcher.predict(test_tfidf)[0]

    # --- SEVERITY OVERRIDE & JURISDICTION GUARDRAIL (USING STEMMING) ---
    lower_tokens = [t.lower() for t in tokens]
    stemmed_tokens = set(stemmer.stem(t) for t in lower_tokens)
    
    # Target roots instead of exact words (e.g., 'crash' catches 'crashed', 'crashes')
    p1_stems = {"heart", "attack", "blood", "bleed", "unconsci", "fire", "shot", "gun", "trauma", "collaps", "stab", "kill", "dead"}
    p2_stems = {"fight", "assault", "robberi", "stolen", "hit", "run", "suspici", "trespass", "scream", "brawl", "crash", "accid", "car", "vehicl", "smash"}
    p5_stems = {"water", "electr", "power", "outag", "leak", "pipe", "tap", "plumb", "ac"}
    out_of_jurisdiction = {"sharjah", "abu dhabi", "ajman", "fujairah", "umm al quwain", "ras al khaimah"}

    if any(w in raw_text.lower() for w in out_of_jurisdiction):
        predicted_priority = "Priority 6: Code Black - Out of Jurisdiction (Transfer)"
    elif any(w in stemmed_tokens for w in p1_stems):
        predicted_priority = "Priority 1: Code Red - Life Threatening (999)"
    elif any(w in stemmed_tokens for w in p2_stems):
        predicted_priority = "Priority 2: Code Amber - Urgent Field Patrol (999)"
    elif any(w in stemmed_tokens for w in p5_stems):
        predicted_priority = "Priority 5: Code Blue - Utility & Municipal Services"
    elif test_tfidf.nnz == 0 or best_similarity < 0.05:
        predicted_priority = "Priority 3: Code Yellow - Non-Emergency / Tourist (901)"
    else:
        predicted_priority = base_knn_prediction

    nearest_matches = [{"Matched Protocol": incident_texts[idx], "Assigned Tier": incident_labels[idx], "Cosine Similarity": f"{(1.0 - dist):.4f}"} for dist, idx in zip(distances[0], neighbor_indices[0])]

    # NER Extraction
    ner_tree = ne_chunk(pos_tags)
    entities = [{"Entity": " ".join(c[0] for c in chunk), "Category": chunk.label()} for chunk in ner_tree if hasattr(chunk, 'label')]

    poi_patterns = ["yas waterworld", "burj khalifa", "dubai mall", "sheikh zayed road", "hamdan street", "dalma mall", "sharjah"]
    raw_lower = raw_text.lower()
    for poi in poi_patterns:
        if poi in raw_lower and not any(e["Entity"].lower() == poi for e in entities):
            cat = "OUT-OF-JURISDICTION" if poi == "sharjah" else "FACILITY / GPE"
            entities.append({"Entity": poi.title(), "Category": cat})

    # CFG Action Extraction
    action_grammar = r"ACTION: {<VB|VBP|VBD|VBN><DT>?<JJ.*>*<NN.*>+}"
    chunk_parser = RegexpParser(action_grammar)
    tree = chunk_parser.parse(pos_tags)
    
    raw_extracted_actions = [" ".join(leaf[0] for leaf in subtree.leaves()) for subtree in tree.subtrees() if subtree.label() == "ACTION"]
    
    invalid_action_verbs = {"am", "is", "are", "was", "were", "be", "been", "do", "does", "have", "has", "had"}
    caller_directives = [act for act in raw_extracted_actions if act.split()[0].lower() not in invalid_action_verbs]

    # Assign System Protocols
    system_directives = []
    if "Priority 1" in predicted_priority:
        system_directives = ["Dispatch rapid paramedic unit", "Alert Dubai Hospital Trauma Unit", "Establish clear traffic corridor"]
    elif "Priority 2" in predicted_priority:
        system_directives = ["Assign nearest traffic/field patrol", "Verify incident perimeter and vehicle damages"]
    elif "Priority 6" in predicted_priority:
        system_directives = ["Transfer caller to Federal Police / National Ambulance", "Log incident as out-of-emirate jurisdiction"]
    elif "Priority 5" in predicted_priority:
        system_directives = ["Transfer caller to Dubai Electricity & Water Authority (DEWA)", "Log out-of-jurisdiction municipal request"]
    elif "Priority 3" in predicted_priority:
        system_directives = ["Route caller to Dubai Tourist Police Concierge (901)", "Transmit verified GIS coordinates"]
    else:
        system_directives = ["Archive administrative briefing log"]

    return {
        "raw_text": raw_text,
        "sentences": sentences,
        "tokens": tokens,
        "pos_tags": pos_tags,
        "morphology": morphology,
        "bow_features": test_bow.nnz,
        "tfidf_features": test_tfidf.nnz,
        "priority": predicted_priority,
        "nearest_matches": nearest_matches,
        "entities": entities,
        "caller_directives": caller_directives,
        "system_directives": system_directives,
        "telemetry": {"Units": detected_units, "Phones": detected_phones, "Times": detected_times}
    }

# --- 4. PROFESSIONAL DUBAI POLICE CAD REPORT GENERATOR ---
def generate_dubai_police_cad_record(data):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if "Priority 1" in data["priority"] or "Priority 2" in data["priority"]:
        cad_channel = "DIRECT 999 CAD DISPATCH CHANNEL"
    elif "Priority 6" in data["priority"]:
        cad_channel = "FEDERAL TRANSFER DESK (OUT OF JURISDICTION)"
    elif "Priority 5" in data["priority"]:
        cad_channel = "MUNICIPAL TRANSFER (DEWA / RTA / MUNICIPALITY)"
    else:
        cad_channel = "CITIZEN SERVICE 901 ENQUIRY LOG"
    
    locations = [e["Entity"] for e in data["entities"] if "GPE" in e["Category"] or "FACILITY" in e["Category"] or "JURISDICTION" in e["Category"]]
    
    record = [
        "=" * 78,
        "  GOVERNMENT OF DUBAI — GENERAL HEADQUARTERS OF DUBAI POLICE",
        "  GENERAL DEPARTMENT OF OPERATIONS — COMMAND & CONTROL CENTRE (CCC)",
        "=" * 78,
        f"INCIDENT LOG ID   : CAD-DXB-{datetime.datetime.now().strftime('%y%m%d')}-{abs(hash(data['raw_text'])) % 10000:04d}",
        f"DISPATCH ROUTE    : {cad_channel}",
        f"OPERATIONAL TIER  : {data['priority']}",
        f"INGEST TIMESTAMP  : {now}",
        f"FIELD UNITS       : {', '.join(data['telemetry']['Units']) if data['telemetry']['Units'] else 'No Tactical Unit Required'}",
        f"IDENTIFIED SECTOR : {', '.join(locations) if locations else 'Location Pin Requested from Telemetry'}",
        "-" * 78,
        "ACOUSTIC SATELLITE TRANSCRIPTION RECORD (VERBATIM):",
        f"\"{data['raw_text']}\"",
        "-" * 78,
        "CALLER-ISSUED DIRECTIVES (NLP CFG EXTRACTED):"
    ]
    
    if data["caller_directives"]:
        for idx, item in enumerate(data["caller_directives"], 1):
            record.append(f"  > \"{item}\"")
    else:
        record.append("  > None isolated.")
        
    record.append("-" * 78)
    record.append("SYSTEM-ASSIGNED ACTION PROTOCOLS:")
    for idx, item in enumerate(data["system_directives"], 1):
        record.append(f"  {idx}. [ ] {item.upper()}")
        
    record.extend([
        "-" * 78,
        "COMPUTATIONAL LINGUISTICS & PROTOCOL VALIDATION AUDIT:",
        f"  • Lexical Complexity : {len(data['tokens'])} tokens across {len(data['sentences'])} clause boundary(ies)",
        f"  • Nearest KNN Match  : \"{data['nearest_matches'][0]['Matched Protocol'][:45]}...\"",
        f"  • Triage Override    : {'ACTIVE (Stemming/Keyword Escalation)' if data['nearest_matches'][0]['Assigned Tier'] != data['priority'] else 'INACTIVE (Standard KNN)'}",
        "=" * 78
    ])
    return "\n".join(record)

# --- 5. STREAMLIT FRONTEND WORKSPACE ---
st.markdown("### 1. Audio Ingest & Scenario Simulation")
col1, col2 = st.columns([1.2, 1])

with col1:
    audio_stream = st.audio_input("Record Live Audio Transmission")

with col2:
    presets = [
        "None (Use Live Audio or Manual Box)",
        "hello hi my name is calling from Sharjah someone crashed into my car from back can you send someone to my location immediately",
        "from past three days there is no tap water coming in my bathroom",
        "I am new Dubai and I would like to know about the police and the government and how are things here I can you suggest me any places and also there is some fight going on down of my house",
        "where is the Dalma Mall"
    ]
    selected_preset = st.selectbox("Simulate Dubai Police Test Transmissions:", presets)
    manual_text = st.text_input("Or Input Raw Spoken String:")

active_text = manual_text.strip() if manual_text.strip() else (selected_preset if selected_preset != "None (Use Live Audio or Manual Box)" else None)
if audio_stream is not None and not active_text:
    recognizer = sr.Recognizer()
    with st.spinner("Decoding transmission acoustic signal..."):
        try:
            with sr.AudioFile(audio_stream) as src:
                active_text = recognizer.recognize_google(recognizer.record(src))
        except: st.error("Audio signal unintelligible.")

if active_text:
    data = process_police_transcript(active_text)
    official_record = generate_dubai_police_cad_record(data)
    
    st.divider()
    l_col, r_col = st.columns([1.1, 1])
    
    with l_col:
        st.subheader("2. Dubai Police CAD Dispatch & Operational Record")
        if "Priority 1" in data["priority"]: st.error(f"🚨 **999 EMERGENCY:** {data['priority']}")
        elif "Priority 2" in data["priority"]: st.warning(f"⚠️ **URGENT FIELD DISPATCH:** {data['priority']}")
        elif "Priority 3" in data["priority"]: st.info(f"ℹ️ **TOURIST & PUBLIC SERVICE:** {data['priority']}")
        elif "Priority 6" in data["priority"]: st.info(f"🌐 **FEDERAL JURISDICTION TRANSFER:** {data['priority']}")
        elif "Priority 5" in data["priority"]: st.info(f"💧 **MUNICIPAL/UTILITY TRANSFER:** {data['priority']}")
        else: st.success(f"📋 **ADMINISTRATIVE BRIEFING:** {data['priority']}")
            
        st.markdown("**Official Police Operations Log:**")
        st.markdown(f'<div class="report-box">{official_record}</div>', unsafe_allow_html=True)

    with r_col:
        st.subheader("3. Computational Linguistics Inspection")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentences", len(data["sentences"]))
        m2.metric("Tokens", len(data["tokens"]))
        m3.metric("BoW Dim", data["bow_features"])
        m4.metric("TF-IDF Dim", data["tfidf_features"])

        t_act, t_ner, t_morph, t_knn = st.tabs(["Action Plan", "NER", "Stem/Lemma", "Vector Matches"])
        
        with t_act:
            st.write("**Caller Directives (CFG Extracted):**")
            for item in data["caller_directives"]: st.warning(f"🗣️ **Caller Demands:** {item}")
            st.write("**System Action Protocols:**")
            for item in data["system_directives"]: st.success(f"✔ **Protocol Action:** {item}")
        with t_ner:
            st.write("**Entity Isolation:**")
            if data["entities"]: st.dataframe(pd.DataFrame(data["entities"]), use_container_width=True)
        with t_morph:
            st.dataframe(pd.DataFrame(data["morphology"]), use_container_width=True)
        with t_knn:
            st.write(f"**Assessed Tier:** `{data['priority']}`")
            st.dataframe(pd.DataFrame(data["nearest_matches"]), use_container_width=True)