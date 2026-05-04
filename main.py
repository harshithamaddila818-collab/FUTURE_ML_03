import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# SETUP
# =========================
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# =========================
# SKILL LIST
# =========================
skills_list = [
    "python", "machine learning", "ml", "nlp",
    "sql", "java", "deep learning", "tensorflow"
]

# =========================
# CLEAN TEXT
# =========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# =========================
# EXTRACT SKILLS
# =========================
def extract_skills(text):
    text = text.lower()
    return {skill for skill in skills_list if skill in text}

# =========================
# LOAD DATA
# =========================
resumes = pd.read_csv("resumes.csv")

with open("job_description.txt", "r") as f:
    job_desc = f.read()

print("✅ Data Loaded")

# =========================
# CLEAN DATA
# =========================
resumes['clean_resume'] = resumes['resume'].apply(clean_text)
job_clean = clean_text(job_desc)

# =========================
# TF-IDF SIMILARITY
# =========================
texts = resumes['clean_resume'].tolist() + [job_clean]

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(texts)

job_vector = vectors[-1]
resume_vectors = vectors[:-1]

similarity_scores = cosine_similarity(resume_vectors, job_vector).flatten()

# =========================
# SKILL MATCHING
# =========================
job_skills = extract_skills(job_desc)

def calculate_skill_score(resume_text):
    resume_skills = extract_skills(resume_text)
    if len(job_skills) == 0:
        return 0
    return len(resume_skills & job_skills) / len(job_skills)

def get_missing_skills(resume_text):
    resume_skills = extract_skills(resume_text)
    return list(job_skills - resume_skills)

resumes['similarity_score'] = similarity_scores
resumes['skill_score'] = resumes['resume'].apply(calculate_skill_score)

# =========================
# FINAL SCORE (IMPORTANT)
# =========================
# 70% similarity + 30% skill match
resumes['final_score'] = (
    0.7 * resumes['similarity_score'] +
    0.3 * resumes['skill_score']
)

resumes['final_score'] = (resumes['final_score'] * 100).round(1)

# =========================
# MISSING SKILLS
# =========================
resumes['missing_skills'] = resumes['resume'].apply(get_missing_skills)

# =========================
# RANKING
# =========================
resumes = resumes.sort_values(by='final_score', ascending=False)

# =========================
# OUTPUT
# =========================
print("\n🏆 Candidate Ranking (Improved System):\n")
print(resumes[['name', 'final_score', 'missing_skills']])