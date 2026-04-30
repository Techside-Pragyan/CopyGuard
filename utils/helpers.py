import plotly.express as px
import numpy as np

def highlight_text(sentences, sim_matrix, threshold=0.7):
    """
    Highlight sentences in HTML format that have a similarity score above the threshold.
    Returns HTML string.
    """
    if sim_matrix.size == 0 or len(sentences) == 0:
        return " ".join(sentences)
        
    max_sims = np.max(sim_matrix, axis=1)
    highlighted_html = "<div style='line-height: 1.6; padding: 10px; background-color: #f9f9f9; border-radius: 5px; color: #333;'>"
    
    for i, sentence in enumerate(sentences):
        # Prevent index out of bounds if there's a mismatch
        if i >= len(max_sims):
            break
            
        sim = max_sims[i]
        if sim >= threshold:
            # Color intensity based on similarity
            intensity = int((sim - threshold) / (1 - threshold) * 200) + 55 if sim > threshold else 55
            # Red highlight
            color = f"rgba(255, {255 - intensity}, {255 - intensity}, 0.7)"
            highlighted_html += f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px; font-weight: 500;" title="Similarity: {sim:.2f}">{sentence}</span> '
        else:
            highlighted_html += f'<span>{sentence}</span> '
            
    highlighted_html += "</div>"
    return highlighted_html

def plot_similarity_heatmap(sim_matrix):
    """
    Generates a Plotly heatmap for sentence similarities.
    """
    if sim_matrix.size == 0:
        return None
        
    fig = px.imshow(sim_matrix, 
                    labels=dict(x="Document 2 Sentences", y="Document 1 Sentences", color="Similarity"),
                    color_continuous_scale="Reds",
                    aspect="auto")
    fig.update_layout(
        title="Sentence Similarity Heatmap",
        xaxis_title="Source Text Sentences",
        yaxis_title="Input Text Sentences",
        plot_bgcolor='white'
    )
    return fig
