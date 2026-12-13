import os
import re
import datetime
import pandas as pd
import streamlit as st
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, ne_chunk, RegexpParser
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CSE 4414 NLP | Emergency Dispatch Triage System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. CLEAN ACADEMIC LIGHT-MODE STYLING ---
st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    h1, h2, h3, h4 {
        font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
        color: #0F172A;
        font-weight: 700;
    }
    .academic-banner {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #991B1B;
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 18px;
    }
    .academic-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 4px 0;
    }
    .academic-subtitle {
        font-size: 0.95rem;
        color: #334155;
        margin: 0 0 10px 0;
    }
    .academic-meta {
        font-size: 0.88rem;
        color: #1E293B;
        line-height: 1.55;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #0F172A !important;
    }
    .cad-record-box {
        background-color: #F8FAFC;
        border: 1px solid #94A3B8;
        border-radius: 6px;
        padding: 16px 18px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.88rem;
        line-height: 1.48;
        color: #0F172A;
        white-space: pre-wrap;
        word-wrap: break-word;
    }
    .tier-badge {
        padding: 11px 14px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.94rem;
        margin-bottom: 12px;
        border: 1px solid;
    }
    .tier-red {
        background-color: #FEF2F2;
        border-color: #DC2626;
        color: #991B1B;
    }
    .tier-amber {
        background-color: #FFFBEB;
        border-color: #D97706;
        color: #92400E;
    }
    .tier-yellow {
        background-color: #EFF6FF;
        border-color: #2563EB;
        color: #1E40AF;
    }
    .tier-blue {
        background-color: #F0F9FF;
        border-color: #0284C7;
        color: #075985;
    }
    .tier-black {
        background-color: #F1F5F9;
        border-color: #475569;
        color: #1E293B;
    }
    .tier-white {
        background-color: #F0FDF4;
        border-color: #16A34A;
        color: #166534;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. UNIVERSITY HEADER WITH MANIPAL LOGO ---
logo_candidates = ["manipal logo.png", "mahe_logo.png", "manipal_logo.png", "assets/manipal logo.png", "assets/mahe_logo.png"]
logo_path = next((p for p in logo_candidates if os.path.exists(p)), None)

hdr_left, hdr_right = st.columns([1.15, 3.85], vertical_alignment="center")
with hdr_left:
    if logo_path:
        st.image(logo_path, width=230)
    else:
        st.markdown("**MANIPAL ACADEMY OF HIGHER EDUCATION**\n\n*Dubai Campus*")

with hdr_right:
    st.markdown("""
        <div class="academic-banner">
            <div class="academic-title">Automated Emergency Dispatch Triage and CAD Incident Synthesis System</div>
            <div class="academic-subtitle">B.Tech Computer Science and Engineering (VII Semester) | Course: CSE 4414 - Natural Language Processing</div>
            <p class="academic-meta">
                <strong>Submitted By:</strong> Joel Sudeep Chand Aravapalli (Registration No. 230101013) &nbsp;|&nbsp;
                <strong>Submitted To:</strong> Prof. Sunduz Zehra<br>
                <strong>Institution:</strong> Manipal Academy of Higher Education (MAHE), Dubai Campus &nbsp;|&nbsp;
                <strong>NLP Pipeline:</strong> Tokenization, Regex Telemetry, POS Tagging, NER, Stemming/Lemmatization, CFG Parsing, BoW &amp; TF-IDF KNN
            </p>
        </div>
    """, unsafe_allow_html=True)

# --- 4. ENSURE NLTK RESOURCES ARE AVAILABLE ---
@st.cache_resource
def load_nltk_resources():
    resources = [
        'punkt', 'punkt_tab', 'averaged_perceptron_tagger_eng',
        'maxent_ne_chunker', 'maxent_ne_chunker_tab',
        'words', 'wordnet', 'omw-1.4'
    ]
    for res in resources:
        try:
            nltk.data.find(res)
        except LookupError:
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass
    return True

load_nltk_resources()

# --- 5. LOAD EXTERNAL CSV CORPUS (900 RECORDS) ---
CORPUS_PATH = "dubai_police_dispatch_corpus.csv"

@st.cache_data
def load_dispatch_corpus(csv_path):
    if not os.path.exists(csv_path):
        st.error(f"Corpus file '{csv_path}' not found in project root directory.")
        st.stop()
    df = pd.read_csv(csv_path)
    return df

corpus_df = load_dispatch_corpus(CORPUS_PATH)

@st.cache_resource
def init_nlp_models(df):
    texts = df["caller_transcript"].astype(str).tolist()
    labels = df["priority_tier"].astype(str).tolist()

    bow = CountVectorizer(stop_words='english')
    bow.fit(texts)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
    X_tfidf = tfidf.fit_transform(texts)

    knn = KNeighborsClassifier(n_neighbors=5, metric='cosine')
    knn.fit(X_tfidf, labels)
    return bow, tfidf, knn

bow_vectorizer, tfidf_vectorizer, knn_matcher = init_nlp_models(corpus_df)

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

# --- 6. COMPUTATIONAL LINGUISTICS & DISPATCH TRIAGE PIPELINE ---
def process_police_transcript(raw_text):
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    # Regex Telemetry Extraction
    phone_pattern = r'\b(?:\+971|00971|0)?(?:5[0124568]|2|3|4|6|7|9)\d{7}\b|\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'
    unit_pattern = r'\b(?:Patrol|Squad|Unit|Car|Rescue|Ambulance)[-\s]?\d+\b'
    time_pattern = r'\b\d{1,2}:\d{2}(?:\s?[APap][Mm])?\b'

    detected_phones = re.findall(phone_pattern, raw_text, re.IGNORECASE)
    detected_units = re.findall(unit_pattern, raw_text, re.IGNORECASE)
    detected_times = re.findall(time_pattern, raw_text)

    # Sentence Segmentation, Tokenization & POS Tagging
    sentences = sent_tokenize(raw_text)
    tokens = word_tokenize(raw_text)
    pos_tags = pos_tag(tokens)

    morphology = [
        {
            "Token": w,
            "POS Tag": t,
            "Porter Stem": stemmer.stem(w),
            "WordNet Lemma": lemmatizer.lemmatize(w.lower(), pos=get_wordnet_pos(t))
        }
        for w, t in pos_tags[:20] if w.isalpha()
    ]

    # Bag-of-Words & TF-IDF Vectorization + Top-5 KNN Matching
    test_bow = bow_vectorizer.transform([raw_text])
    test_tfidf = tfidf_vectorizer.transform([raw_text])

    distances, neighbor_indices = knn_matcher.kneighbors(test_tfidf)
    best_similarity = 1.0 - distances[0][0]
    base_knn_prediction = knn_matcher.predict(test_tfidf)[0]

    # Severity Override & Jurisdiction Guardrail via Porter Stemming
    lower_tokens = [t.lower() for t in tokens]
    stemmed_tokens = set(stemmer.stem(t) for t in lower_tokens)

    p1_stems = {"heart", "attack", "blood", "bleed", "unconsci", "fire", "shot", "gun", "trauma", "collaps", "stab", "kill", "dead", "chok", "seizur", "explos"}
    p2_stems = {"fight", "assault", "robberi", "stolen", "hit", "run", "suspici", "trespass", "scream", "brawl", "crash", "accid", "car", "vehicl", "smash", "burglari", "intrud"}
    p5_stems = {"water", "electr", "power", "outag", "leak", "pipe", "tap", "plumb", "streetlight"}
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

    nearest_matches = []
    for dist, idx in zip(distances[0], neighbor_indices[0]):
        row = corpus_df.iloc[idx]
        nearest_matches.append({
            "Incident ID": row["incident_id"],
            "Category": row["incident_category"],
            "Corpus Transcript": row["caller_transcript"],
            "Assigned Tier": row["priority_tier"],
            "Cosine Similarity": round(float(1.0 - dist), 4)
        })

    # Named Entity Recognition (NLTK NE Chunker + UAE Landmark Rules)
    ner_tree = ne_chunk(pos_tags)
    entities = [
        {"Entity": " ".join(c[0] for c in chunk), "Category": chunk.label()}
        for chunk in ner_tree if hasattr(chunk, 'label')
    ]

    poi_patterns = [
        "yas waterworld", "burj khalifa", "dubai mall", "sheikh zayed road",
        "al khail road", "dalma mall", "dubai frame", "museum of the future",
        "sharjah", "abu dhabi", "ajman", "ras al khaimah", "fujairah"
    ]
    raw_lower = raw_text.lower()
    for poi in poi_patterns:
        if poi in raw_lower and not any(e["Entity"].lower() == poi for e in entities):
            cat = "OUT-OF-JURISDICTION" if poi in out_of_jurisdiction else "FACILITY / GPE"
            entities.append({"Entity": poi.title(), "Category": cat})

    # Context-Free Grammar (CFG) Action Directive Extraction
    action_grammar = r"ACTION: {<VB|VBP|VBD|VBN><DT>?<JJ.*>*<NN.*>+}"
    chunk_parser = RegexpParser(action_grammar)
    tree = chunk_parser.parse(pos_tags)

    raw_extracted_actions = [
        " ".join(leaf[0] for leaf in subtree.leaves())
        for subtree in tree.subtrees() if subtree.label() == "ACTION"
    ]
    invalid_action_verbs = {"am", "is", "are", "was", "were", "be", "been", "do", "does", "have", "has", "had"}
    caller_directives = [
        act for act in raw_extracted_actions
        if act.split()[0].lower() not in invalid_action_verbs
    ]

    # System Response Protocols
    if "Priority 1" in predicted_priority:
        system_directives = [
            "Dispatch rapid paramedic and civil defense rescue unit",
            "Alert Dubai Hospital Trauma Unit for incoming critical case",
            "Establish clear emergency traffic corridor"
        ]
    elif "Priority 2" in predicted_priority:
        system_directives = [
            "Assign nearest traffic or field patrol unit",
            "Verify incident perimeter and record scene details"
        ]
    elif "Priority 6" in predicted_priority:
        system_directives = [
            "Transfer caller to Federal Police / National Ambulance",
            "Log incident as out-of-emirate jurisdiction"
        ]
    elif "Priority 5" in predicted_priority:
        system_directives = [
            "Transfer caller to Dubai Electricity and Water Authority (DEWA)",
            "Log municipal utility service referral"
        ]
    elif "Priority 3" in predicted_priority:
        system_directives = [
            "Route caller to Dubai Tourist Police Concierge (901)",
            "Transmit verified GIS coordinates and public service guidance"
        ]
    else:
        system_directives = [
            "Archive administrative shift briefing log"
        ]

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

# --- 7. CAD OPERATIONAL RECORD FORMATTER (CLEAN PLAIN TEXT, NO EM-DASHES) ---
def generate_dubai_police_cad_record(data):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if "Priority 1" in data["priority"] or "Priority 2" in data["priority"]:
        cad_channel = "DIRECT 999 CAD DISPATCH CHANNEL"
    elif "Priority 6" in data["priority"]:
        cad_channel = "FEDERAL TRANSFER DESK (OUT OF JURISDICTION)"
    elif "Priority 5" in data["priority"]:
        cad_channel = "MUNICIPAL TRANSFER (DEWA / RTA / MUNICIPALITY)"
    elif "Priority 3" in data["priority"]:
        cad_channel = "CITIZEN SERVICE 901 ENQUIRY LOG"
    else:
        cad_channel = "INTERNAL OPERATIONS LOG"

    locations = [
        e["Entity"] for e in data["entities"]
        if "GPE" in e["Category"] or "FACILITY" in e["Category"] or "JURISDICTION" in e["Category"]
    ]

    record = [
        "=" * 76,
        "  GOVERNMENT OF DUBAI | GENERAL HEADQUARTERS OF DUBAI POLICE",
        "  GENERAL DEPARTMENT OF OPERATIONS | COMMAND & CONTROL CENTRE (CCC)",
        "=" * 76,
        f"INCIDENT LOG ID   : CAD-DXB-{datetime.datetime.now().strftime('%y%m%d')}-{abs(hash(data['raw_text'])) % 10000:04d}",
        f"DISPATCH ROUTE    : {cad_channel}",
        f"OPERATIONAL TIER  : {data['priority']}",
        f"INGEST TIMESTAMP  : {now}",
        f"FIELD UNITS       : {', '.join(data['telemetry']['Units']) if data['telemetry']['Units'] else 'No Tactical Unit Specified'}",
        f"CONTACT TELEMETRY : {', '.join(data['telemetry']['Phones']) if data['telemetry']['Phones'] else 'Caller Line ID Pending'}",
        f"IDENTIFIED SECTOR : {', '.join(locations) if locations else 'Location Pin Requested from Telemetry'}",
        "-" * 76,
        "CALLER TRANSCRIPTION RECORD (VERBATIM):",
        f"\"{data['raw_text']}\"",
        "-" * 76,
        "CALLER-ISSUED DIRECTIVES (NLP CFG EXTRACTED):"
    ]

    if data["caller_directives"]:
        for item in data["caller_directives"]:
            record.append(f"  > \"{item}\"")
    else:
        record.append("  > None isolated.")

    record.append("-" * 76)
    record.append("SYSTEM-ASSIGNED ACTION PROTOCOLS:")
    for idx, item in enumerate(data["system_directives"], 1):
        record.append(f"  {idx}. [ ] {item.upper()}")

    override_active = data["nearest_matches"][0]["Assigned Tier"] != data["priority"]
    record.extend([
        "-" * 76,
        "COMPUTATIONAL LINGUISTICS & PROTOCOL VALIDATION AUDIT:",
        f"  * Lexical Complexity : {len(data['tokens'])} tokens across {len(data['sentences'])} sentence(s)",
        f"  * Corpus Size        : {len(corpus_df)} indexed CAD dispatch records",
        f"  * Top KNN Match      : {data['nearest_matches'][0]['Incident ID']} (Sim: {data['nearest_matches'][0]['Cosine Similarity']})",
        f"  * Triage Guardrail   : {'ACTIVE (Stemming/Jurisdiction Rule)' if override_active else 'INACTIVE (Direct TF-IDF KNN Match)'}",
        "=" * 76
    ])
    return "\n".join(record)

# --- 8. MAIN APPLICATION WORKSPACE TABS ---
tab_dispatch, tab_corpus = st.tabs([
    "Live Dispatch and NLP Triage Engine",
    f"Dispatch Corpus Explorer ({len(corpus_df)} Records)"
])

with tab_dispatch:
    st.subheader("1. Audio Ingest and Scenario Simulation")
    col1, col2 = st.columns([1.15, 1])

    with col1:
        audio_stream = st.audio_input("Record Live Caller Audio Transmission")

    with col2:
        presets = [
            "None (Use Live Audio or Manual Input)",
            "hello hi my name is calling from Sharjah someone crashed into my car from back can you send someone to my location immediately",
            "from past three days there is no tap water coming in my bathroom",
            "I am new to Dubai and I would like to know about the police and can you suggest any places and also there is some fight going on outside my house",
            "where is the Dalma Mall located how can I navigate there",
            "elderly man collapsed near Dubai Mall Metro Link unresponsive severe cardiac arrest send ambulance immediately"
        ]
        selected_preset = st.selectbox("Select Test Dispatch Transmission:", presets)
        manual_text = st.text_input("Or Enter Custom Caller Transcript:")

    active_text = (
        manual_text.strip()
        if manual_text.strip()
        else (selected_preset if selected_preset != "None (Use Live Audio or Manual Input)" else None)
    )

    if audio_stream is not None and not active_text:
        if SR_AVAILABLE:
            recognizer = sr.Recognizer()
            with st.spinner("Transcribing audio signal..."):
                try:
                    with sr.AudioFile(audio_stream) as src:
                        active_text = recognizer.recognize_google(recognizer.record(src))
                except Exception:
                    st.error("Audio signal could not be transcribed. Please speak clearly or use the text input.")
        else:
            st.warning("SpeechRecognition module is unavailable in this environment. Use the text input or preset scenarios.")

    if active_text:
        data = process_police_transcript(active_text)
        official_record = generate_dubai_police_cad_record(data)

        st.divider()
        l_col, r_col = st.columns([1.1, 1])

        with l_col:
            st.subheader("2. Dubai Police CAD Dispatch and Operational Record")
            p_str = data["priority"]
            if "Priority 1" in p_str:
                badge_cls, badge_tag = "tier-red", "999 LIFE-THREATENING EMERGENCY"
            elif "Priority 2" in p_str:
                badge_cls, badge_tag = "tier-amber", "999 URGENT FIELD PATROL"
            elif "Priority 3" in p_str:
                badge_cls, badge_tag = "tier-yellow", "901 TOURIST & PUBLIC SERVICE"
            elif "Priority 6" in p_str:
                badge_cls, badge_tag = "tier-black", "FEDERAL JURISDICTION TRANSFER"
            elif "Priority 5" in p_str:
                badge_cls, badge_tag = "tier-blue", "MUNICIPAL / UTILITY TRANSFER"
            else:
                badge_cls, badge_tag = "tier-white", "INTERNAL OPERATIONS LOG"

            st.markdown(
                f'<div class="tier-badge {badge_cls}">[{badge_tag}] &nbsp; {p_str}</div>',
                unsafe_allow_html=True
            )

            st.markdown("**Generated CAD Dispatch Log:**")
            st.markdown(f'<div class="cad-record-box">{official_record}</div>', unsafe_allow_html=True)

            st.download_button(
                label="Download CAD Dispatch Log (.txt)",
                data=official_record,
                file_name=f"CAD_Dispatch_Log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

        with r_col:
            st.subheader("3. Computational Linguistics Inspection")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Sentences", len(data["sentences"]))
            m2.metric("Tokens", len(data["tokens"]))
            m3.metric("BoW Features", data["bow_features"])
            m4.metric("TF-IDF Features", data["tfidf_features"])

            t_act, t_ner, t_morph, t_knn = st.tabs([
                "Triage & Action Plan",
                "Named Entities (NER)",
                "Stemming vs. Lemma",
                "TF-IDF KNN Matches"
            ])

            with t_act:
                st.markdown("**Caller Directives (CFG Noun-Verb Phrase Extraction):**")
                if data["caller_directives"]:
                    for item in data["caller_directives"]:
                        st.info(f"Caller Directive: {item}")
                else:
                    st.write("No explicit imperative verb-noun directive isolated.")

                st.markdown("**System Response Protocols:**")
                for item in data["system_directives"]:
                    st.success(f"Assigned Protocol: {item}")

            with t_ner:
                st.markdown("**Extracted Named Entities & Locations:**")
                if data["entities"]:
                    st.dataframe(pd.DataFrame(data["entities"]), hide_index=True)
                else:
                    st.write("No named entities detected in transcript.")

                st.markdown("**Regex Telemetry Extraction:**")
                tel_rows = [
                    {"Telemetry Field": "Field Units", "Extracted Values": ", ".join(data["telemetry"]["Units"]) or "None"},
                    {"Telemetry Field": "Phone Numbers", "Extracted Values": ", ".join(data["telemetry"]["Phones"]) or "None"},
                    {"Telemetry Field": "Timestamps", "Extracted Values": ", ".join(data["telemetry"]["Times"]) or "None"}
                ]
                st.dataframe(pd.DataFrame(tel_rows), hide_index=True)

            with t_morph:
                st.markdown("**Token-Level Morphological Normalization (Porter Stemmer vs. WordNet Lemmatizer):**")
                st.dataframe(pd.DataFrame(data["morphology"]), hide_index=True)

            with t_knn:
                st.markdown(f"**Final Assessed Tier:** `{data['priority']}`")
                st.markdown("**Top-5 Nearest Historical Incidents (TF-IDF Bigram Cosine Similarity):**")
                st.dataframe(pd.DataFrame(data["nearest_matches"]), hide_index=True)

with tab_corpus:
    st.subheader("Dubai Police Multi-Tier Dispatch Corpus (dubai_police_dispatch_corpus.csv)")
    st.write(
        "This corpus contains 900 structured emergency and non-emergency dispatch records used to train "
        "the Bag-of-Words vectorizer, TF-IDF bigram matrix, and Cosine K-Nearest Neighbors classifier."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Corpus Records", f"{len(corpus_df):,}")
    c2.metric("Priority Tier Classes", corpus_df["priority_tier"].nunique())
    c3.metric("TF-IDF Vocabulary Size", f"{len(tfidf_vectorizer.vocabulary_):,}")
    c4.metric("Avg. Tokens per Call", f"{corpus_df['token_count'].mean():.1f}")

    st.divider()
    dist_left, dist_right = st.columns([1.15, 1])

    with dist_left:
        st.markdown("**Corpus Distribution Across Priority Tiers:**")
        summary_df = (
            corpus_df.groupby(["priority_tier", "dispatch_channel"])
            .size()
            .reset_index(name="Record Count")
        )
        summary_df["Share (%)"] = (summary_df["Record Count"] / len(corpus_df) * 100).round(1)
        summary_df.columns = ["Priority Tier", "Dispatch Channel", "Record Count", "Share (%)"]
        st.dataframe(summary_df, hide_index=True)

    with dist_right:
        st.markdown("**Record Count by Priority Code:**")
        chart_series = corpus_df["priority_tier"].value_counts().sort_index()
        st.bar_chart(chart_series)

    st.divider()
    st.markdown("**Interactive Corpus Search and Filter:**")
    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        tier_filter = st.selectbox(
            "Filter by Priority Tier:",
            ["All Tiers"] + sorted(corpus_df["priority_tier"].unique().tolist())
        )
    with f2:
        cat_filter = st.selectbox(
            "Filter by Incident Category:",
            ["All Categories"] + sorted(corpus_df["incident_category"].unique().tolist())
        )
    with f3:
        keyword_query = st.text_input("Search Transcript Keyword:")

    filtered_df = corpus_df.copy()
    if tier_filter != "All Tiers":
        filtered_df = filtered_df[filtered_df["priority_tier"] == tier_filter]
    if cat_filter != "All Categories":
        filtered_df = filtered_df[filtered_df["incident_category"] == cat_filter]
    if keyword_query.strip():
        filtered_df = filtered_df[
            filtered_df["caller_transcript"].str.contains(keyword_query.strip(), case=False, na=False)
        ]

    st.caption(f"Showing {len(filtered_df)} of {len(corpus_df)} records.")
    st.dataframe(filtered_df, hide_index=True, height=380)

    st.download_button(
        label="Download Full Dataset (dubai_police_dispatch_corpus.csv)",
        data=corpus_df.to_csv(index=False).encode("utf-8"),
        file_name="dubai_police_dispatch_corpus.csv",
        mime="text/csv"
    )
