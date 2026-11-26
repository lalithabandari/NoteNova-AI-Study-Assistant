# ✦ NoteNova – AI Study Notes Assistant

**Learn smarter. Not harder.**

NoteNova is a personal AI learning space that helps students understand their study materials using AI. Upload a PDF, ask questions, generate summaries, and create practice quizzes from your notes.

## 🚀 Features

- **PDF Upload:** Upload study notes in PDF format.
- **AI Question Answering:** Ask questions about your uploaded notes.
- **RAG-based Search:** Retrieve relevant text chunks from the PDF to help answer questions.
- **PDF Summary:** Generate a simple summary of your study material.
- **Quiz Generator:** Create multiple-choice practice questions from your notes.
- **Source Pages:** View the PDF pages used to answer your question.

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- Gemini Embeddings
- PyPDF
- NumPy
- Python-dotenv

## 🧠 How It Works

1. Upload a PDF study document.
2. NoteNova extracts the text from the PDF.
3. The text is divided into smaller chunks.
4. Gemini creates embeddings for the chunks.
5. When a student asks a question, NoteNova compares the question embedding with the document embeddings.
6. The most relevant chunks are retrieved.
7. Gemini generates an answer using the retrieved context.

## 📦 Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd AI-PROJECT-1
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install streamlit pypdf python-dotenv google-genai numpy
```

## 🔑 API Key Setup

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_gemini_api_key
```

Do not upload your API key to GitHub.

## ▶️ Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📸 Screenshots

Add screenshots of:

- NoteNova homepage
- PDF upload
- AI answer
- Quiz generator
- PDF summary

## 🎯 Project Goal

The goal of NoteNova is to make studying easier by helping students understand their notes, find important information, and practice what they have learned.

---

**Built with Python, Streamlit, and Google Gemini.**   




Slide 1 — Project Introduction
NoteNova ✦
AI Study Notes Assistant

Learn smarter. Not harder.

Slide 2 — Problem
- Students spend time searching through lengthy notes.
- Difficult topics can be hard to understand.
- Students need a simple way to revise and practice.

Slide 3 — Solution

NoteNova allows students to upload PDF notes and use AI to:
- Ask questions
- Generate summaries
- Create practice quizzes

Slide 4 — Technologies
- Python and Streamlit
- Google Gemini API
- Gemini Embeddings
- RAG, cosine similarity, and PDF text extraction

Slide 5 — Demo and Conclusion

Demonstrate uploading a PDF, asking a question, generating a quiz, and creating a summary.

NoteNova makes personal study materials easier to explore and revise.