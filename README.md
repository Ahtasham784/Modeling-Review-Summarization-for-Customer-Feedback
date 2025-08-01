# Modeling-Review-Summarization-for-Customer-Feedback
# Install Kaggle library
!pip install kaggle

# Upload the kaggle.json file
from google.colab import files
files.upload()  # Upload your kaggle.json here

# Move to proper directory and set permissions
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download dataset from Kaggle
!kaggle datasets download -d snap/amazon-fine-food-reviews
!unzip amazon-fine-food-reviews.zip
# Text Preprocessing
import pandas as pd
import spacy
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re

# Load model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])  # Disable unused components for speed

# Load dataset
df = pd.read_csv("Reviews.csv")
df = df[['Text']].dropna()
df = df[df['Text'].str.count(r'\.') >= 2]  # Only keep longer reviews
df = df.sample(3000, random_state=42)      # Reduce size for testing speed

# Preprocess using spaCy nlp.pipe (FAST)
cleaned = []

for doc in nlp.pipe(df['Text'].tolist(), batch_size=64, n_process=-1):
    tokens = [token.lemma_ for token in doc if token.is_alpha and token.text not in ENGLISH_STOP_WORDS]
    cleaned.append(" ".join(tokens))

df['clean_text'] = cleaned
df = df.drop_duplicates(subset=['clean_text']).dropna(subset=['clean_text'])

print("✅ Preprocessing finished. Cleaned rows:", len(df))
# Topic Modeling
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Create document-term matrix
vectorizer = CountVectorizer(max_df=0.95, min_df=5, stop_words='english')
X = vectorizer.fit_transform(df['clean_text'])

# Fit LDA model
lda = LatentDirichletAllocation(n_components=5, random_state=42)
lda.fit(X)

# Show topics
terms = vectorizer.get_feature_names_out()
for idx, topic in enumerate(lda.components_):
    top_words = [terms[i] for i in topic.argsort()[-10:]]
    print(f"\n🟢 Topic {idx+1}: {' | '.join(top_words)}")
# Review Summarization
!pip install transformers -q
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Combine reviews and truncate to model limit
text_chunk = " ".join(df['Text'].dropna().sample(10).tolist())[:1024]

summary = summarizer(text_chunk, max_length=130, min_length=30, do_sample=False)
print("📝 Summary:\n", summary[0]['summary_text'])
# Clustering
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import numpy as np

# Load embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Encode reviews
embeddings = embedder.encode(df['clean_text'].tolist(), show_progress_bar=True)

# Apply KMeans clustering
n_clusters = 5  # You can change this
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
df['cluster'] = kmeans.fit_predict(embeddings)
# Visualization
from wordcloud import WordCloud
import matplotlib.pyplot as plt

for i in range(n_clusters):
    cluster_reviews = df[df['cluster'] == i]['clean_text']
    text = " ".join(cluster_reviews)
    
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title(f"🟢 Word Cloud for Cluster {i}")
    plt.show()
# Topic Distribution Bar Chart
import seaborn as sns

sns.countplot(data=df, x='cluster', palette='Set2')
plt.title("📊 Review Count per Cluster")
plt.xlabel("Cluster Label")
plt.ylabel("Number of Reviews")
plt.show()
# Summary Box Per Topic
from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

for i in range(n_clusters):
    cluster_texts = df[df['cluster'] == i]['Text'].dropna().sample(min(10, len(df[df['cluster'] == i])), random_state=42).tolist()
    text_chunk = " ".join(cluster_texts)[:1024]

    summary = summarizer(text_chunk, max_length=130, min_length=30, do_sample=False)
    print(f"📦 Summary for Cluster {i}:\n{summary[0]['summary_text']}\n{'-'*100}")

