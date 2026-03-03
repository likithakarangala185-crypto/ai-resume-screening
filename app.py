import streamlit as st
import pdfplumber
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Safely Read Job Description
# -----------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
job_file_path = os.path.join(current_dir, "job_description.txt")

with open(job_file_path, "r", encoding="utf-8") as file:
    job_description = file.read()

job_embedding = model.encode(job_description)


# Add Resume Text Extraction Function
# -----------------------------
# Extract Text from PDF
# -----------------------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text

# Add Streamlit UI Title
st.title("🤖 AI Resume Screening System")
st.write("Upload resume(s) to check match with Job Description")

# Allow Resume Upload (for multiple resumes)
uploaded_files = st.file_uploader(
    "Upload Resumes",
    type="pdf",
    accept_multiple_files=True
)

# Convert Resume to Embedding (for multiple resumes )
if uploaded_files:
    scores = []

    for uploaded_file in uploaded_files:
        resume_text = extract_text_from_pdf(uploaded_file)
        resume_embedding = model.encode(resume_text)

        similarity = cosine_similarity(
            [resume_embedding],
            [job_embedding]
        )[0][0]

        scores.append((uploaded_file.name, similarity))

    # Sort by highest score
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    st.write("### 📊 Candidate Ranking")

    for rank, (name, score) in enumerate(scores, start=1):
        st.write(f"{rank}. {name} — {round(score*100, 2)}% match")