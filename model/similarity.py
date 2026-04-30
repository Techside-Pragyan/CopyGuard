import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tfidf_cosine_similarity(text1, text2):
    """
    Computes TF-IDF based cosine similarity between two texts.
    """
    if not text1 or not text2:
        return 0.0
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([text1, text2])
    return cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

def compute_sentence_similarity_matrix(sentences1, sentences2, model):
    """
    Computes cosine similarity matrix between two lists of sentences using Sentence-BERT.
    """
    if not sentences1 or not sentences2:
        return np.array([[]])
    
    embeddings1 = model.encode(sentences1)
    embeddings2 = model.encode(sentences2)
    return cosine_similarity(embeddings1, embeddings2)

def calculate_plagiarism_score(sim_matrix, threshold=0.7):
    """
    Calculate an overall plagiarism percentage based on the similarity matrix.
    Checks how many sentences in doc1 have a strong match in doc2.
    """
    if sim_matrix.size == 0:
        return 0.0
    
    # For each sentence in doc1, find max similarity in doc2
    max_sims = np.max(sim_matrix, axis=1)
    
    # Filter sentences that exceed the threshold
    plagiarized_sentences = max_sims[max_sims >= threshold]
    
    if len(max_sims) == 0:
        return 0.0
        
    score = np.sum(plagiarized_sentences) / len(max_sims)
    return min(float(score) * 100, 100.0) # return as percentage (0-100)
