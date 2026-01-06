# Appendix A: Data Preprocessing


import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import TruncatedSVD

# 1. Data Loading
cvs_df = pd.read_csv("CV's.csv")
jobs_df = pd.read_csv("Jobs.csv")

# 2. Basic Data Profiling
print(cvs_df.info())
print(jobs_df.info())

print(cvs_df.isnull().sum())
print(jobs_df.isnull().sum())

# 3. Text Cleaning Function
def clean_text(text):
    text = text.lower()                          
    text = re.sub(r'[^a-zA-Z ]', '', text)       
    text = re.sub(r'\s+', ' ', text).strip()   
    return text

# Apply cleaning
cvs_df['clean_cv'] = cvs_df['CV_description'].apply(clean_text)
jobs_df['clean_job_desc'] = jobs_df['job_description'].apply(clean_text)
jobs_df['clean_job_skills'] = jobs_df['job_skill_set'].apply(clean_text)

# Combine job text features
jobs_df['combined_job_text'] = (
    jobs_df['clean_job_desc'] + " " + jobs_df['clean_job_skills']
)

# 4. Label Encoding (Target Variable)
label_encoder = LabelEncoder()
cvs_df['label'] = label_encoder.fit_transform(cvs_df['accepted_or_not'])
# Accepted -> 1, Rejected -> 0

# 5. Feature Engineering: TF-IDF
tfidf = TfidfVectorizer(
    max_features=300,
    stop_words='english'
)

# Fit on both CVs and Jobs text
combined_text = pd.concat([
    cvs_df['clean_cv'],
    jobs_df['combined_job_text']
])

tfidf.fit(combined_text)

# Transform CV text
X_cvs = tfidf.transform(cvs_df['clean_cv'])

# 6. Dimensionality Reduction (SVD)
svd = TruncatedSVD(n_components=100, random_state=42)
X_cvs_reduced = svd.fit_transform(X_cvs)

# 7. Final Prepared Dataset
X = X_cvs_reduced
y = cvs_df['label']

print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)

# 8. Save Prepared Data
np.save("X_features.npy", X)
np.save("y_labels.npy", y)

print("Preprocessing completed successfully.")
