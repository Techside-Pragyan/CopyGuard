# CopyGuard - AI Plagiarism Detector 🛡️

CopyGuard is a production-ready AI-powered Plagiarism Detection Web Application. It compares input text or documents with source references to calculate a plagiarism percentage and highlight similar sentences.

## Features ✨
- **Multi-Format Support**: Accept text input directly or upload files (`TXT`, `PDF`, `DOCX`).
- **Advanced NLP Techniques**: 
  - *Semantic Similarity* using **Sentence-BERT** embeddings for context-aware plagiarism detection.
  - *Lexical Similarity* using **TF-IDF + Cosine Similarity**.
- **Visual Analytics**: Interactive similarity heatmaps using Plotly.
- **Smart Highlighting**: Visually flags plagiarized or highly similar sentences.
- **Customizable Thresholds**: Adjust the similarity sensitivity directly from the UI.
- **Modern UI**: Built with Streamlit for a clean, responsive, and intuitive user experience.

## Tech Stack 🛠️
- **Backend & Logic**: Python
- **Machine Learning & NLP**: Scikit-learn, NLTK, Sentence-Transformers (Hugging Face)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Frontend**: Streamlit
- **File Parsing**: PyPDF2, python-docx

## Project Structure 📁
```
CopyGuard/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── data/                      # Directory for sample test files
│   ├── sample_input.txt
│   └── sample_source.txt
├── model/                     # Similarity logic
│   ├── __init__.py
│   └── similarity.py          # TF-IDF and SBERT calculations
├── preprocessing/             # Text and file processing
│   ├── __init__.py
│   ├── file_reader.py         # PDF, DOCX, TXT parsers
│   └── text_processor.py      # NLTK tokenization & cleaning
└── utils/                     # Helper functions
    ├── __init__.py
    └── helpers.py             # UI Highlighting & Heatmap logic
```

## Installation 🚀

1. **Clone the repository:**
```bash
git clone https://github.com/Techside-Pragyan/CopyGuard.git
cd CopyGuard
```

2. **Create a virtual environment (Optional but recommended):**
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage 💡

1. **Run the Streamlit application:**
```bash
streamlit run app.py
```

2. **Navigate to the provided Local URL** (usually `http://localhost:8501`).

3. **Choose your comparison mode:**
   - **Text vs Text**: Paste two texts directly into the text boxes.
   - **File vs File**: Upload two documents (PDF, DOCX, or TXT) to compare.

4. **Adjust Settings:** Use the sidebar to switch between Sentence-BERT and TF-IDF methods, and tweak the similarity threshold.

## License 📄
[MIT License](LICENSE)