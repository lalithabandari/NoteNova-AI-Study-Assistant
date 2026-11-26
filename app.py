
import os
import io
import hashlib

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types


# -------------------- Page setup --------------------

st.set_page_config(
    page_title="NoteNova | AI Study Space",
    page_icon="✦",
    layout="wide",
)


# -------------------- Gemini setup --------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("GEMINI_API_KEY is missing. Add it to your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)

CHAT_MODEL = "gemini-3.1-flash-lite"
EMBED_MODEL = "gemini-embedding-001"


# -------------------- Custom design --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
  background: radial-gradient(ellipse at top left, #20204b 0%, transparent 45%),
             linear-gradient(135deg, #0b1020, #111827 65%, #101426);
  color: #f5f3ff;
  font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  max-width: 1100px;
  padding-top: 3rem;
  padding-bottom: 4rem;
}

#MainMenu, footer {
  visibility: hidden;
}

.hero-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 52px;
  font-weight: 700;
  letter-spacing: -2px;
  line-height: 1.1;
  color: white;
  margin-bottom: 12px;
}

.gradient-text {
  background: linear-gradient(90deg, #a78bfa, #67e8f9);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-subtitle {
  color: #a5b4fc;
  font-size: 17px;
  margin-bottom: 35px;
}

.top-label {
  display: inline-block;
  padding: 8px 14px;
  border: 1px solid #37356a;
  border-radius: 30px;
  background: rgba(124,58,237,.12);
  color: #c4b5fd;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 1px;
  margin-bottom: 25px;
}

.feature-card {
  background: rgba(25,32,57,.8);
  border: 1px solid #303653;
  border-radius: 18px;
  padding: 22px;
  min-height: 140px;
  margin-bottom: 15px;
}

.feature-icon {
  font-size: 25px;
  margin-bottom: 12px;
}

.feature-title {
  color: #f5f3ff;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 17px;
  font-weight: 600;
  margin-bottom: 7px;
}

.feature-description {
  color: #9ca3c7;
  font-size: 13px;
  line-height: 1.6;
}

[data-testid="stFileUploader"] {
  background: rgba(25,32,57,.8);
  border: 1px dashed #7771c9;
  border-radius: 18px;
  padding: 20px;
}

[data-testid="stFileUploader"] section {
  background: transparent;
}

[data-testid="stFileUploader"] button {
  background: #7c3aed;
  color: white;
  border: none;
  border-radius: 10px;
}

.stButton button {
  background: linear-gradient(90deg, #7c3aed, #6366f1);
  color: white;
  border: none;
  border-radius: 12px;
  padding: 10px 24px;
  font-weight: 600;
}

[data-testid="stTextInput"] input {
  background: #192039;
  color: #f5f3ff;
  border: 1px solid #37356a;
  border-radius: 12px;
}

[data-testid="stTextInput"] input:focus {
  border: 1px solid #a78bfa;
  box-shadow: 0 0 0 2px rgba(167,139,250,.15);
}

.stAlert {
  border-radius: 12px;
}

hr {
  border-color: #303653;
}

.custom-footer {
  text-align: center;
  color: #717b9f;
  font-size: 12px;
  margin-top: 45px;
}
</style>
""", unsafe_allow_html=True)


# -------------------- PDF helper --------------------

def extract_pdf(uploaded_file):
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))

    page_texts = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            page_texts.append({
                "page": page_number,
                "text": text
            })

    return page_texts


# -------------------- Text chunking --------------------

def make_chunks(page_texts, chunk_size=850, overlap=120):
    chunks = []

    step = chunk_size - overlap

    for page in page_texts:
        text = page["text"]

        for start in range(0, len(text), step):
            part = text[start:start + chunk_size].strip()

            if part:
                chunks.append({
                    "text": part,
                    "page": page["page"]
                })

    return chunks


# -------------------- Gemini embeddings --------------------

def get_embeddings(texts, task_type):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        ),
    )

    if not result.embeddings:
        raise RuntimeError("Gemini returned no embeddings.")

    return [
        item.values
        for item in result.embeddings
    ]


# -------------------- Similarity calculation --------------------

def cosine_similarity(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    denom = np.linalg.norm(a) * np.linalg.norm(b)

    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


# -------------------- Session state --------------------

if "indexed_file_hash" not in st.session_state:
    st.session_state.indexed_file_hash = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "chunk_embeddings" not in st.session_state:
    st.session_state.chunk_embeddings = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""


# -------------------- Header --------------------

st.markdown(
    '<div class="top-label">✦ YOUR PERSONAL AI LEARNING SPACE</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero-title">
    Learn smarter.<br>
    <span class="gradient-text">Not harder.</span>
</div>

<div class="hero-subtitle">
    Your notes, your questions, your AI study companion.
</div>
""", unsafe_allow_html=True)


# -------------------- Feature cards --------------------

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📚</div>
        <div class="feature-title">Your knowledge</div>
        <div class="feature-description">
            Upload your study notes and keep your learning material in one place.
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">✦</div>
        <div class="feature-title">AI-powered learning</div>
        <div class="feature-description">
            Turn complex study material into clear and simple explanations.
        </div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <div class="feature-title">Study efficiently</div>
        <div class="feature-description">
            Find important information without searching every page manually.
        </div>
    </div>
    """, unsafe_allow_html=True)


# -------------------- Upload PDF --------------------

st.markdown("### ✦ Upload your study material")

st.caption(
    "PDF documents only · Start with your lecture notes or textbook"
)

uploaded_file = st.file_uploader(
    "Choose your PDF",
    type=["pdf"],
    label_visibility="collapsed"
)


# -------------------- Read and index PDF --------------------

if uploaded_file:

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    st.success(
        f"📄 {uploaded_file.name} uploaded successfully!"
    )

    if st.session_state.indexed_file_hash != file_hash:

        # Clear old index when a different PDF is uploaded
        st.session_state.indexed_file_hash = None
        st.session_state.chunks = []
        st.session_state.chunk_embeddings = []
        st.session_state.pdf_text = ""

        try:

            with st.spinner("Reading your PDF..."):

                pages = extract_pdf(uploaded_file)

                pdf_text = "\n\n".join(
                    item["text"]
                    for item in pages
                )

            if not pdf_text.strip():

                st.warning(
                    "This PDF has no selectable text. "
                    "It may be a scanned document."
                )

            else:

                st.session_state.pdf_text = pdf_text

                chunks = make_chunks(pages)

                # Keep the first version manageable for API requests
                chunks = chunks[:40]

                if not chunks:

                    st.warning(
                        "No text chunks could be created from this PDF."
                    )

                else:

                    with st.spinner(
                        f"Creating a knowledge base from {len(chunks)} chunks..."
                    ):

                        texts = [
                            chunk["text"]
                            for chunk in chunks
                        ]

                        vectors = get_embeddings(
                            texts,
                            "RETRIEVAL_DOCUMENT"
                        )

                    if len(vectors) != len(chunks):

                        raise RuntimeError(
                            "The number of embeddings did not "
                            "match the PDF chunks."
                        )

                    st.session_state.chunks = chunks

                    st.session_state.chunk_embeddings = vectors

                    st.session_state.indexed_file_hash = file_hash

                    st.success(
                        "✨ AI knowledge base created successfully!"
                    )

        except Exception as error:

            st.error(
                "Could not read or index this PDF. Please try again."
            )

            st.caption(f"Details: {error}")


    # -------------------- Show extracted text --------------------

    if st.session_state.pdf_text:

        with st.expander("📖 View extracted PDF text"):

            st.text_area(
                "Extracted notes",
                st.session_state.pdf_text,
                height=250
            )


# -------------------- Ask questions --------------------

if uploaded_file and st.session_state.indexed_file_hash:

    st.markdown("### ✦ Ask your AI study assistant")

    question = st.text_input(
        "What would you like to know about your notes?",
        placeholder="Explain this document in simple words...",
        key="question_input",
    )

    if st.button("Ask NoteNova ✦"):

        if not question.strip():

            st.warning("Please type a question first.")

        else:

            try:

                with st.spinner("NoteNova is thinking..."):

                    # Embed the student's question
                    question_vector = get_embeddings(
                        [question],
                        "RETRIEVAL_QUERY"
                    )[0]


                    # Compare question with PDF chunks
                    scores = [
                        cosine_similarity(
                            question_vector,
                            vector
                        )
                        for vector in st.session_state.chunk_embeddings
                    ]


                    # Select the 4 most relevant chunks
                    best_indices = np.argsort(scores)[-4:][::-1]

                    selected_chunks = [
                        st.session_state.chunks[i]
                        for i in best_indices
                    ]


                    # Prepare context with page numbers
                    context = "\n\n".join(
                        f"PDF page {chunk['page']}:\n{chunk['text']}"
                        for chunk in selected_chunks
                    )


                    # Prompt for Gemini
                    prompt = f"""You are NoteNova, a helpful study assistant.

Answer the student's question using the PDF context below.
Explain simply and clearly. Do not invent facts.
If the answer is not in the context, say you couldn't find it in the uploaded notes.

PDF CONTEXT:
{context}

STUDENT QUESTION:
{question}
"""


                    # Generate answer
                    answer = client.models.generate_content(
                        model=CHAT_MODEL,
                        contents=prompt,
                    )


                # -------------------- Display answer --------------------

                st.markdown("### ✨ AI Answer")

                if answer.text:

                    st.write(answer.text)

                else:

                    st.warning(
                        "The model returned an empty answer. Please try again."
                    )


                # -------------------- Show source pages --------------------

                source_pages = sorted({
                    chunk["page"]
                    for chunk in selected_chunks
                })

                st.caption(
                    "📖 Retrieved PDF page(s): "
                    + ", ".join(map(str, source_pages))
                )


                # -------------------- Show retrieved context --------------------

                with st.expander("🔍 View retrieved context"):

                    for chunk in selected_chunks:

                        st.markdown(
                            f"**PDF page {chunk['page']}**"
                        )

                        st.write(chunk["text"])

                        st.divider()


            except Exception as error:

                st.error(
                    "The AI request failed. Please wait and try again."
                )

                st.caption(f"Details: {error}")

# -------------------- Quiz Generator --------------------

st.markdown("### ✦ Generate a quiz from your notes")

st.caption(
    "Test your knowledge with practice questions created from your uploaded PDF."
)

if st.session_state.pdf_text:

    if st.button("Generate Quiz ✨"):

        try:

            with st.spinner("Creating your quiz..."):

                quiz_prompt = f"""
You are NoteNova, an AI study assistant.

Create 5 multiple-choice questions based only on the study notes below.

For each question:
- Give 4 options (A, B, C, D).
- Clearly show the correct answer.
- Give a short explanation.

Use simple language.

STUDY NOTES:
{st.session_state.pdf_text[:12000]}
"""

                quiz_response = client.models.generate_content(
                    model=CHAT_MODEL,
                    contents=quiz_prompt,
                )

            st.markdown("### 📝 Your Practice Quiz")

            if quiz_response.text:
                st.markdown(quiz_response.text)
            else:
                st.warning("The AI did not generate a quiz. Please try again.")

        except Exception as error:

            st.error("Could not generate the quiz. Please try again.")

            st.caption(f"Details: {error}")

else:

    st.info("Please upload a PDF first to generate a quiz.")

# -------------------- PDF Summary Generator --------------------

st.markdown("### ✦ Summarize your study notes")

st.caption("Get a simple summary of your uploaded PDF.")

if st.session_state.pdf_text:

    if st.button("Generate Summary ✨"):

        try:
            with st.spinner("Summarizing your notes..."):

                summary_prompt = f"""
You are NoteNova, a helpful study assistant.

Summarize the following study notes in simple language.

Include:
1. Main topic
2. Important points
3. Key definitions
4. Important facts to remember

Use clear headings and bullet points.
Only use information from the notes.

STUDY NOTES:
{st.session_state.pdf_text[:15000]}
"""

                summary_response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=summary_prompt,
)

            st.markdown("### 📚 Your PDF Summary")

            if summary_response.text:
                st.markdown(summary_response.text)
            else:
                st.warning("No summary was generated. Please try again.")

        except Exception as error:
            st.error("Could not generate the summary.")
            st.caption(f"Details: {error}")

else:
    st.info("Please upload a PDF first.")
# -------------------- Footer --------------------

st.markdown(
    '<div class="custom-footer">'
    'NOTENOVA · BUILT WITH PYTHON & STREAMLIT'
    '</div>',
    unsafe_allow_html=True
)
