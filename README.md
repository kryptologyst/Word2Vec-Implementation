# Word2Vec Implementation

This project provides a Python implementation of the Word2Vec model using the Gensim library. Word2Vec is a neural network-based model that learns dense vector representations for words based on their context, capturing semantic relationships.

## Description

The script trains a Word2Vec model on the Brown Corpus from the NLTK library. It then demonstrates how to explore the learned word embeddings by finding the most similar words to a given word and visualizing a set of words in a 2D space using PCA.

## Setup

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/your-username/word2vec-implementation.git
    cd word2vec-implementation
    ```

2.  **Install the dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## Usage

You can run the script from the command line with the following arguments:

*   `--explore`: The word to explore for similarity (default: `money`).
*   `--visualize`: A list of words to visualize (default: `['king', 'queen', 'man', 'woman', 'money', 'bank', 'school', 'teacher', 'student', 'war']`).

### Examples

*   **Run with default settings:**

    ```bash
    python 0080.py
    ```

*   **Explore a different word:**

    ```bash
    python 0080.py --explore 'love'
    ```

*   **Visualize a different set of words:**

    ```bash
    python 0080.py --visualize 'apple' 'orange' 'banana' 'grape'
    ```
# Word2Vec-Implementation
