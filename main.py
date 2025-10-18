import requests
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# response = requests.get("https://api.alquran.cloud/v1/quran/quran-uthmani")
response = requests.get("https://api.alquran.cloud/v1/quran/en.asad")
if response.status_code == 200 :
    data = []
    surah = response.json()["data"]["surahs"]

    for i in surah:
      
        for ayah in i["ayahs"]:
          
           data.append({
               "Surah Name" : i["englishName"],
                "traslation" : i["englishNameTranslation"],
                "Surah Num": i["number"],
                "Ayah Num" : ayah["numberInSurah"],
               "text": ayah["text"]
           })

      
df = pd.DataFrame(data)
print(df.head())

df.to_csv("eng_translation.csv",index=False)

df["cleaned_text"] = df["text"].str.lower()

df["cleaned_text"]=df["cleaned_text"].apply(
    lambda x : re.sub(r"[^a-z\s]","",str(x))
)
df["cleaned_text"] = df["cleaned_text"].apply(
    lambda x: re.sub(r"\s+"," ",x).strip()
)
nltk.download("punkt")
nltk.download("punkt_tab") 
df["tokens"] = df["cleaned_text"].apply(word_tokenize)

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

df["tokens"] = df["tokens"].apply(
    lambda x: [word for word in x if word not in stop_words]
)




print(df[["text", "cleaned_text", "tokens"]].head())
