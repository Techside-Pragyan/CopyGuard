import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
import os

# Set custom nltk data path to avoid downloading to system dirs if possible, or just download
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

def preprocess_text(text, lower=True, remove_stopwords=True, lemmatize=True):
    if lower:
        text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    tokens = word_tokenize(text)
    
    if remove_stopwords:
        try:
            stop_words = set(stopwords.words('english'))
            tokens = [word for word in tokens if word not in stop_words]
        except Exception:
            pass # fallback if not downloaded
        
    if lemmatize:
        try:
            lemmatizer = WordNetLemmatizer()
            tokens = [lemmatizer.lemmatize(word) for word in tokens]
        except Exception:
            pass
        
    return " ".join(tokens)

def get_sentences(text):
    try:
        return sent_tokenize(text)
    except Exception:
        # Fallback to simple split if NLTK fails
        return [s.strip() for s in text.replace('?', '.').replace('!', '.').split('.') if s.strip()]
