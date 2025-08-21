import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("data/campaigns.csv")

print("les infos du dataset")
print(df.info())

print("les 5 premieres lignes du dataset")
print(df.describe())

df['send_time'] = pd.to_datetime(df['send_time'].str.strip().str.replace('"', ''), format="%Y-%m-%d %H:%M")
df['hour'] = df['send_time'].dt.hour
df['day_of_week'] = df['send_time'].dt.day_name()

plt.figure(figsize=(8, 4))
sns.barplot(data=df, x='hour', y='open_rate')
plt.title('Open Rate by Hour of Day')
plt.savefig("plots/open_rate_by_hour.png")
plt.close()

plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='open_rate', y='click_rate')
plt.title('Open Rate vs Click Rate')
plt.savefig("plots/open_vs_click_rate.png")
plt.close()


text = " ".join(df['subject'].astype(str))
WordCloud = WordCloud(width=800, height=400, background_color='white').generate(text)

plt.figure(figsize=(10, 5))
plt.imshow(WordCloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of Email Subjects')
plt.savefig("plots/word_cloud_email_subjects.png")
plt.close()

print("Les graphiques ont ete sauvegardes dans le dossier 'plots'.")
print("Analyse terminee.")


