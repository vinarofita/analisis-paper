import re
import fitz  # pymupdf
import nltk
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import defaultdict, Counter

# ================================
# DOWNLOAD RESOURCE NLTK (AMAN)
# ================================
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ================================
# 1. LOAD & EKSTRAK PDF
# ================================
def extract_text_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    full_text = ""

    for page in doc:
        full_text += page.get_text()

    return full_text


# ================================
# 2. SPLIT KALIMAT
# ================================
def split_sentences(text):
    sentences = sent_tokenize(text)
    df = pd.DataFrame(sentences, columns=["kalimat"])
    return df


# ================================
# 3. CLEANING TEXT
# ================================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocessing(df):
    df = df.dropna()
    df = df[df["kalimat"].str.strip() != ""]
    df["cleaning"] = df["kalimat"].apply(clean_text)

    stop_words = set(stopwords.words("indonesian"))
    all_words = []

    for text in df["cleaning"]:
        tokens = word_tokenize(text)
        filtered = [w for w in tokens if w not in stop_words and len(w) > 2]
        all_words.extend(filtered)

    return df, all_words


# ================================
# 4. CO-OCCURRENCE MATRIX
# ================================
def build_cooccurrence(words, window_size=8):
    co_occurrences = defaultdict(Counter)

    for i, word in enumerate(words):
        for j in range(max(0, i - window_size), min(len(words), i + window_size + 1)):
            if i != j:
                co_occurrences[word][words[j]] += 1

    return co_occurrences


def build_co_matrix(co_occurrences):
    unique_words = list(co_occurrences.keys())
    word_index = {word: idx for idx, word in enumerate(unique_words)}

    matrix = np.zeros((len(unique_words), len(unique_words)), dtype=int)

    for word, neighbors in co_occurrences.items():
        for neighbor, count in neighbors.items():
            if neighbor in word_index:
                matrix[word_index[word]][word_index[neighbor]] = count

    df_matrix = pd.DataFrame(matrix, index=unique_words, columns=unique_words)
    return df_matrix


# ================================
# 5. WORD GRAPH
# ================================
def build_word_graph(co_occurrences):
    G = nx.Graph()

    for word, neighbors in co_occurrences.items():
        for neighbor, count in neighbors.items():
            if count > 0:
                G.add_edge(word, neighbor, weight=count)

    return G


def draw_word_graph(G):
    fig, ax = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.3)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="lightblue",
        node_size=800,
        font_size=9,
        ax=ax
    )

    ax.set_title("Graf Co-occurrence Kata", fontsize=14)
    return fig


# ================================
# 6. PAGE RANK
# ================================
def calculate_pagerank(G, top_n=20):
    pagerank_scores = nx.pagerank(G, alpha=0.85)
    sorted_pr = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)

    df_pr = pd.DataFrame(sorted_pr[:top_n], columns=["Kata", "PageRank"])
    return df_pr
