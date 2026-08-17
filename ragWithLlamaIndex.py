# Bu yapı, sizin daha önce manuel olarak yazdığınız "Eğer veritabanı yoksa oluştur, 
# varsa eskisini sil/oku, metinleri 1000 karakter kes" gibi tüm operasyonel (boilerplate) 
# mantığı arka planda otomatik olarak yürütür. Doğrudan dosyanızı okur, indeksler ve LLM 
# ile harmanlayıp size net cevabı basar.

import os
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.indexes import VectorstoreIndexCreator

os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY"

# 1. Kendi makalenizi yükleyin
loader = TextLoader("cities_skylines_wiki.txt", encoding="utf-8")

# 2. Metin bölme (Chunking), Vektörleştirme ve Veritabanı oluşturma tek satırda yapılır
index = VectorstoreIndexCreator(
    embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
).from_loaders([loader])

# 3. LLM tanımlaması (Geçerli bir model ismi ile)
llm = ChatGoogleGenerativeAI(model="gemini-3.7-flash", temperature=0.3)

# 4. Kendi sorunuzu doğrudan index üzerinden sorun
soru = "Cities Skyline 1 ile alakalı karşılaştırma var mı?"
cevap = index.query(soru, llm=llm)

print(f"💡 YANIT:\n{cevap}")
