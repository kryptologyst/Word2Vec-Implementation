# Project 80. Word2Vec implementation
# Description:
# Word2Vec is a neural network-based model that learns dense vector representations for words based on their context, capturing semantic relationships (e.g., "king - man + woman ≈ queen"). In this project, we implement Word2Vec using Gensim to train embeddings on a sample corpus and visualize word similarities.

# Python Implementation:


import argparse
import nltk
from gensim.models import Word2Vec
from nltk.corpus import brown
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def download_nltk_data():
    """Download necessary NLTK data."""
    nltk.download('punkt')
    nltk.download('brown')

def train_word2vec_model(sentences):
    """Train the Word2Vec model."""
    model = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=5, sg=1, workers=4)
    return model

def explore_model(model, word):
    """Explore the most similar words to a given word."""
    print(f"\nMost similar words to '{word}':")
    print(model.wv.most_similar(word))

def visualize_embeddings(model, words):
    """Visualize word embeddings using PCA."""
    word_vecs = [model.wv[word] for word in words]

    pca = PCA(n_components=2)
    result = pca.fit_transform(word_vecs)

    plt.figure(figsize=(8, 6))
    for i, word in enumerate(words):
        plt.scatter(result[i, 0], result[i, 1])
        plt.text(result[i, 0] + 0.01, result[i, 1] + 0.01, word)
    plt.title("Word2Vec Word Embeddings (PCA Projection)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run the Word2Vec implementation."""
    parser = argparse.ArgumentParser(description='Word2Vec implementation using Gensim.')
    parser.add_argument('--explore', type=str, default='money', help='Word to explore for similarity.')
    parser.add_argument('--visualize', nargs='+', default=['king', 'queen', 'man', 'woman', 'money', 'bank', 'school', 'teacher', 'student', 'war'], help='List of words to visualize.')
    args = parser.parse_args()

    download_nltk_data()
    sentences = brown.sents()
    model = train_word2vec_model(sentences)

    # Explore word vectors
    explore_model(model, args.explore)

    # Visualize a few words in 2D using PCA
    visualize_embeddings(model, args.visualize)

if __name__ == "__main__":
    main()


# 🧠 What This Project Demonstrates:
# Trains Word2Vec embeddings using Gensim on real-world text

# Captures semantic similarity between words

# Visualizes relationships using PCA