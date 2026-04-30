import streamlit as st
from sentence_transformers import SentenceTransformer
import time

from preprocessing.file_reader import extract_text
from preprocessing.text_processor import preprocess_text, get_sentences
from model.similarity import tfidf_cosine_similarity, compute_sentence_similarity_matrix, calculate_plagiarism_score
from utils.helpers import highlight_text, plot_similarity_heatmap

# Page config
st.set_page_config(page_title="CopyGuard - AI Plagiarism Detector", page_icon="🛡️", layout="wide")

# Load model efficiently
@st.cache_resource
def load_model():
    # all-MiniLM-L6-v2 is fast and efficient for sentence embeddings
    return SentenceTransformer('all-MiniLM-L6-v2')

st.title("🛡️ CopyGuard - AI Plagiarism Detector")
st.markdown("Detect plagiarism and calculate similarity using advanced AI models like Sentence-BERT and TF-IDF.")

with st.spinner("Loading AI Models..."):
    model = load_model()

# Sidebar Settings
st.sidebar.header("⚙️ Settings")
similarity_method = st.sidebar.radio("Choose Similarity Method:", ["Sentence-BERT (Semantic)", "TF-IDF (Lexical)"])
similarity_threshold = st.sidebar.slider(
    "Plagiarism Threshold (SBERT)", 
    min_value=0.1, 
    max_value=1.0, 
    value=0.7, 
    step=0.05, 
    help="Sentences with similarity above this threshold will be flagged as plagiarized."
)

tab1, tab2 = st.tabs(["📝 Text vs Text", "📄 File vs File"])

def process_and_display(text1, text2):
    if not text1.strip() or not text2.strip():
        st.warning("Please provide both inputs.")
        return

    with st.spinner("Analyzing text..."):
        # We don't necessarily want to lowercase/remove stopwords for SBERT
        # SBERT handles context better with raw text, but we'll use raw sentences for it.
        sentences1 = get_sentences(text1)
        sentences2 = get_sentences(text2)
        
        # Calculate Similarity
        if similarity_method == "TF-IDF (Lexical)":
            clean_text1 = preprocess_text(text1)
            clean_text2 = preprocess_text(text2)
            score = tfidf_cosine_similarity(clean_text1, clean_text2) * 100
            
            st.metric("Overall Plagiarism Score (TF-IDF)", f"{score:.2f}%")
            if score > 50:
                st.error("High Plagiarism Detected!")
            elif score > 20:
                st.warning("Moderate Plagiarism Detected.")
            else:
                st.success("Low/No Plagiarism Detected.")
                
            st.info("TF-IDF compares overall document lexical similarity. It doesn't provide sentence-level highlighting.")
            
        else:
            # SBERT
            sim_matrix = compute_sentence_similarity_matrix(sentences1, sentences2, model)
            score = calculate_plagiarism_score(sim_matrix, threshold=similarity_threshold)
            
            # Display Score
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Overall Plagiarism Score", f"{score:.2f}%")
            
            with col2:
                if score > 50:
                    st.error("High Plagiarism Detected!")
                elif score > 20:
                    st.warning("Moderate Plagiarism Detected.")
                else:
                    st.success("Low/No Plagiarism Detected.")
            
            st.subheader("Highlighted Sentences (Input 1)")
            st.markdown(highlight_text(sentences1, sim_matrix, threshold=similarity_threshold), unsafe_allow_html=True)
            
            st.subheader("Similarity Heatmap")
            fig = plot_similarity_heatmap(sim_matrix)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

with tab1:
    st.subheader("Compare Text Directly")
    col1, col2 = st.columns(2)
    with col1:
        text_input1 = st.text_area("Input Text 1 (To check)", height=250, value="Artificial intelligence is the simulation of human intelligence processes by machines, especially computer systems.")
    with col2:
        text_input2 = st.text_area("Source Text 2 (Reference)", height=250, value="AI is the simulation of human intelligence by machines and computer systems.")
        
    if st.button("Check Plagiarism", key="btn_text"):
        process_and_display(text_input1, text_input2)

with tab2:
    st.subheader("Compare Documents")
    col1, col2 = st.columns(2)
    with col1:
        file1 = st.file_uploader("Upload Document 1 (To check)", type=['txt', 'pdf', 'docx'])
    with col2:
        file2 = st.file_uploader("Upload Document 2 (Reference)", type=['txt', 'pdf', 'docx'])
        
    if st.button("Check Plagiarism", key="btn_file"):
        if file1 and file2:
            try:
                text_input1 = extract_text(file1)
                text_input2 = extract_text(file2)
                process_and_display(text_input1, text_input2)
            except Exception as e:
                st.error(f"Error processing files: {e}")
        else:
            st.warning("Please upload both files.")
