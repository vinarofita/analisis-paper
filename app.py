import streamlit as st
from utils import *

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Paper Analysis",
    page_icon="📘",
    layout="wide"
)

# ================================
# HEADER
# ================================
st.markdown(
    """
    <h1 style='text-align:center;'>📘 Paper Co-Coherence & PageRank Analyzer</h1>
    <p style='text-align:center; color:gray;'>
        Analisis keterkaitan kata dan kepentingan kata pada dokumen ilmiah
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# ================================
# INIT SESSION STATE
# ================================
if "words" not in st.session_state:
    st.session_state.words = None
if "graph" not in st.session_state:
    st.session_state.graph = None
if "pagerank" not in st.session_state:
    st.session_state.pagerank = None

# ================================
# UPLOAD PDF
# ================================
st.subheader("📂 Upload Dokumen PDF")

uploaded_file = st.file_uploader(
    "Pilih file PDF",
    type=["pdf"]
)

if uploaded_file:
    with st.spinner("🔍 Memproses dokumen..."):
        text = extract_text_from_pdf(uploaded_file)
        df_sentences = split_sentences(text)
        df_clean, words = preprocessing(df_sentences)

        st.session_state.words = words

    st.success("✅ Dokumen berhasil diproses")
    st.info(
        f"📄 Total Kalimat: {len(df_clean)} | 🔤 Total Kata Unik: {len(set(words))}"
    )

# ================================
# WORD GRAPH
# ================================
st.markdown("---")
st.subheader("🔗 Word Graph (Co-Occurrence)")

if st.session_state.words is not None:
    if st.button("Tampilkan Word Graph"):
        co_occ = build_cooccurrence(st.session_state.words)
        G = build_word_graph(co_occ)

        st.session_state.graph = G

    if st.session_state.graph is not None:
        fig = draw_word_graph(st.session_state.graph)
        st.pyplot(fig)
else:
    st.warning("⚠️ Upload dokumen terlebih dahulu")

# ================================
# PAGE RANK
# ================================
st.markdown("---")
st.subheader("🏆 Hasil PageRank Kata")

if st.session_state.graph is not None:
    if st.button("Hitung PageRank"):
        df_pr = calculate_pagerank(st.session_state.graph)
        st.session_state.pagerank = df_pr

    if st.session_state.pagerank is not None:
        st.dataframe(
            st.session_state.pagerank,
            use_container_width=True
        )
else:
    st.warning("⚠️ Tampilkan Word Graph terlebih dahulu")

# ================================
# FOOTER
# ================================
st.markdown(
    """
    <hr>
    <p style='text-align:center; color:gray;'>
        © 2025 | Paper Analysis App | Use
    </p>
    """,
    unsafe_allow_html=True
)
