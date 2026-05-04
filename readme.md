# 📄 Resume Screening & Candidate Ranking System

## 📌 Overview
This project is a Machine Learning–based system that automatically analyzes resumes and ranks candidates based on their relevance to a given job description.

The system helps simulate real-world hiring tools by:
- Comparing resumes with job requirements
- Scoring candidates based on relevance
- Identifying missing skills

---

## 🎯 Features
- Resume text preprocessing (cleaning, stopword removal)
- Skill extraction using predefined skill dictionary
- Job description parsing
- TF-IDF + cosine similarity for matching
- Skill-based scoring
- Final weighted score (similarity + skill match)
- Candidate ranking system
- Missing skill identification

---

## 🛠️ Tech Stack
- Python
- Pandas
- Scikit-learn
- NLTK

---

## 📊 Scoring Method
The final score is calculated using:

- 70% → Text similarity (TF-IDF + cosine similarity)
- 30% → Skill match score

This combination ensures both contextual relevance and skill-based evaluation.

---

## 📈 Example Output

Input Job Description:
"Looking for candidates with Python, Machine Learning, NLP, and SQL skills."

Output:
- John → 52.5% → Missing: NLP
- Bob → 37.8% → Missing: Machine Learning, SQL
- Alice → 0.0% → Missing: Python, ML, NLP, SQL

---

## 💡 Business Impact
- Reduces manual resume screening effort
- Helps recruiters shortlist candidates faster
- Identifies skill gaps in applicants
- Improves hiring efficiency

---

## ▶️ How to Run

```bash
pip install pandas scikit-learn nltk
python main.py
