# 🧠 RAG (Retrieval-Augmented Generation) Mimarisi

Bu belge, Büyük Dil Modellerinin (LLM) harici ve özelleştirilmiş veri tabanlarıyla entegre çalışmasını sağlayan **RAG (Geri Çağırımla Artırılmış Üretim)** mimarisinin temel kavramlarını, bileşenlerini ve genel akışını açıklar.

![RAG Mimarisi](https://img.shields.io/badge/Architecture-RAG-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![LLM](https://img.shields.io/badge/LLM-HuggingFace%20%7C%20Gemini-orange?style=for-the-badge)

## 📌 İçindekiler
- [Nedir?](#-nedir)
- [Neden RAG?](#-neden-rag)
- [Mimari Bileşenleri](#-mimari-bileşenleri)
- [Sistem Akışı](#-sistem-akışı)
- [Örnek Teknoloji Yığını](#-örnek-teknoloji-yığını)
- [Temel Kullanım Örneği (Python)](#-temel-kullanım-örneği-python)

---

## 📖 Nedir?
**RAG**, standart bir dil modelinin (LLM) halüsinasyon (yanlış bilgi üretme) riskini en aza indirmek için, kullanıcıya yanıt üretmeden önce güvenilir bir "dış bilgi tabanından" (örneğin kurum içi dokümanlar, veritabanları) ilgili bilgileri arayıp getirmesi ve bu bilgileri bağlam olarak kullanarak yanıt oluşturması sürecidir.

## 🚀 Neden RAG?
- **Güncellik:** Modelin baştan eğitilmesine (Fine-tuning) gerek kalmadan yeni verilere anında erişim sağlar.
- **Doğruluk ve Kaynak Gösterme:** Üretilen yanıtların hangi belgeye/veriye dayandığı net olarak izlenebilir.
- **Veri Gizliliği:** Özel veya hassas kurumsal veriler genel LLM eğitimine dahil edilmeden, izole bir vektör veritabanında tutulur.

## 🏗️ Mimari Bileşenleri

1. **Document Loader (Belge Yükleyici):** PDF, HTML, Markdown, TXT veya veritabanı kayıtlarının sisteme alınması.
2. **Text Splitter (Metin Bölütleyici - Chunking):** Uzun metinlerin, LLM'in bağlam penceresine (context window) sığacak anlamlı ve küçük parçalara bölünmesi.
3. **Embedding Model (Gömme Modeli):** Metin parçalarını çok boyutlu uzayda sayısal vektörlere dönüştüren model (örn. Hugging Face modelleri, OpenAI Embeddings).
4. **Vector Database (Vektör Veritabanı):** Vektörleştirilmiş verilerin saklandığı ve hızlı semantik (anlamsal) aramanın yapıldığı veritabanı.
5. **Retriever (Geri Çağırıcı):** Kullanıcı sorgusunu vektöre çevirip, veritabanındaki en benzer "K" (top-k) parçayı getiren mekanizma.
6. **Generator (Üretici - LLM):** Getirilen bağlamı ve orijinal kullanıcı sorgusunu harmanlayarak nihai yanıtı üreten büyük dil modeli.

## 🔄 Sistem Akışı

Sistem iki ana fazdan oluşur:

### 1. Çevrimdışı Faz (Veri Hazırlama / İndeksleme)
`Ham Veri` ➔ `Metin Parçalama (Chunking)` ➔ `Vektörleştirme (Embedding)` ➔ `Vektör Veritabanına Kayıt`

### 2. Çevrimiçi Faz (Sorgu ve Üretim)
`Kullanıcı Sorgusu` ➔ `Sorgunun Vektörleştirilmesi` ➔ `Vektör DB'de Semantik Arama` ➔ `Alakalı Parçaların (Context) Bulunması` ➔ `Sorgu + Context = Genişletilmiş Prompt` ➔ `LLM` ➔ `Nihai Yanıt`

## 🛠️ Örnek Teknoloji Yığını

Yüksek performanslı bir backend ve AI entegrasyonu için tavsiye edilen stack:

- **Orkestrasyon:** LangChain, LlamaIndex
- **Dil:** Python
- **Embedding Modelleri:** Hugging Face (`sentence-transformers`), Google Generative AI Embeddings
- **Vektör Veritabanı:** ChromaDB, Qdrant, Milvus veya pgvector (PostgreSQL)
- **LLM:** Google Gemini, Claude, Llama 3 (Lokal kullanım için Ollama)
- **API Katmanı:** FastAPI (Mikroservis yapısına uygun uç noktalar için)

## 💻 Temel Kullanım Örneği (Python)

Aşağıda temel bir RAG akışının LangChain ve Chroma kullanılarak nasıl kurgulanabileceğine dair sözde kod (pseudo-code) örneği bulunmaktadır:

```python
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Veriyi Yükle ve Parçala
loader = TextLoader("data/kurumsal_bilgiler.txt")
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 2. Embedding Modeli ve Vektör Veritabanı
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

# 3. Retriever (Geri Çağırıcı) Oluştur
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. LLM ve Prompt Tanımlama
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
prompt = PromptTemplate.from_template(
    "Aşağıdaki bağlamı kullanarak soruyu yanıtla:\nBağlam: {context}\nSoru: {question}"
)

# 5. Sorguyu Çalıştır (RAG Zinciri)
soru = "Projenin temel amacı nedir?"
ilgili_belgeler = retriever.invoke(soru)
baglam = "\n".join([doc.page_content for doc in ilgili_belgeler])

cevap = llm.invoke(prompt.format(context=baglam, question=soru))
print(cevap.content)
```


# 🚀 Advanced RAG (Gelişmiş RAG) Mimarisi

Bu belge, kurumsal seviyede yüksek doğruluk oranına sahip, halüsinasyon riskini en aza indiren **Advanced RAG (Gelişmiş Geri Çağırımla Artırılmış Üretim)** sisteminin mimari desenlerini, kullanılan modern algoritmaları ve kalite ölçüm metriklerini içermektedir.

![LangChain](https://img.shields.io/badge/LangChain-blue?style=for-the-badge)
![Cohere](https://img.shields.io/badge/Cohere_Rerank-purple?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Google_Gemini-orange?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-success?style=for-the-badge)

## 📌 İçindekiler
- [Neden Advanced RAG? (Naive RAG'ın Sınırları)](#-neden-advanced-rag-naive-ragın-sınırları)
- [Gelişmiş Mimaride Kullanılan Temel Algoritmalar](#-gelişmiş-mimaride-kullanılan-temel-algoritmalar)
- [Rerank (Yeniden Sıralama) Mekanizması](#-rerank-yeniden-sıralama-mekanizması)
- [Sistem Kalitesini Ölçmek: RAGAS](#-sistem-kalitesini-ölçmek-ragas)
- [Python Entegrasyon Örneği (LCEL + Cohere Rerank)](#-python-entegrasyon-örneği-lcel--cohere-rerank)

---

## 🛑 Neden Advanced RAG? (Naive RAG'ın Sınırları)

Temel (Naive) RAG sistemleri "Veriyi yükle -> Vektörleştir -> En benzer 3 parçayı bul -> Cevapla" mantığıyla çalışır. Ancak bu yaklaşım gerçek dünya senaryolarında yetersiz kalır:
- **Kör Parçalama:** Metni dümdüz (örn. 1000 karakterde bir) kesmek, bağlamın ve konu bütünlüğünün ortadan bölünmesine yol açar.
- **Sınırlı Getirme:** Model sadece ilk birkaç parçayı gördüğü için, belgenin geneline yayılmış cevapları bulamaz.
- **Kesin Eşleşme Başarısızlığı:** Vektör veritabanları (Semantic Search), özel isimler, seri numaraları veya versiyon kodları gibi kesin anahtar kelime eşleşmelerinde zorlanır.
- **Lost in the Middle:** Çok fazla belge getirildiğinde LLM, ortada kalan hayati bilgileri görmezden gelme eğilimindedir.

---

## 🧠 Gelişmiş Mimaride Kullanılan Temel Algoritmalar

### 1. Hybrid Search (Karma Arama)
Sadece anlamsal (vektörel) arama kullanmak yerine, geleneksel anahtar kelime araması (**BM25 Algoritması**) ile vektör aramasını birleştirir. Sonuçlar harmanlanarak (Ensemble Retriever) hem bağlamsal hem de spesifik terimlerde kusursuz eşleşme sağlanır.

### 2. HyDE (Hypothetical Document Embeddings)
Kullanıcının kısa ve belirsiz sorusunu doğrudan veritabanında aramak yerine, LLM'e *"Bu soruya varsayımsal bir cevap yaz"* denilir. Sistem, sorunun kendisi yerine bu "varsayımsal uzun cevabı" veritabanında arar. Bu sayede soru ile resmi dökümanlar arasındaki anlamsal uçurum kapatılır.

### 3. Parent-Child Retriever (Küçükten Büyüğe Getirme)
Metinler çok küçük cümlelere (Child) bölünür ve arama bu keskin cümleler üzerinde yapılır. Ancak LLM'e gönderilirken, sadece eşleşen o cümle değil, cümlenin içinde bulunduğu tüm ana paragraf (Parent) gönderilir. Böylece eşleşme hassasiyeti artarken, LLM'in bağlamı kaybetmesi engellenir.

### 4. Query Expansion (Sorgu Genişletme)
Kullanıcının yazdığı tek bir soru LLM tarafından 3-4 farklı açıdan (eşanlamlı kelimeler veya farklı yapılar kullanılarak) yeniden yazılır. Veritabanında tek bir soruyla değil, bu genişletilmiş soru havuzuyla arama yapılır.

---

## 🎯 Rerank (Yeniden Sıralama) Mekanizması

Base Retriever (Vektör Veritabanı) hızlıdır ama belgelerin *gerçekten* sorunun cevabını içerip içermediğini anlamaz. 
1. Vektör veritabanından daha geniş bir ağ atılarak **toplam 15-20 arası (k=15)** belge çekilir.
2. Bu belgeler **Cohere Rerank** gibi özel bir çapraz kodlayıcı (cross-encoder) modele gönderilir.
3. Rerank modeli, her bir belgeyi dikkatlice okur ve sorunun asıl cevabını içerip içermediğine göre **yeniden puanlar**.
4. Puanlanan belgelerden sadece **en iyi 3 tanesi (top_n=3)** asıl dil modeline (Gemini/Claude vb.) gönderilir.

---

## 📏 Sistem Kalitesini Ölçmek: RAGAS

Advanced RAG sistemlerinin performansı göz kararı değil, **RAGAS (RAG Assessment)** çerçevesi ile 0-1 arası metriklerle ölçülür:

* **Context Precision (Bağlam Hassasiyeti):** Reranker'ın başarısını ölçer. Gelen belgeler gerçekten sorunun cevabını içeriyor mu, yoksa gürültü mü?
* **Context Recall (Bağlam Kapsamı):** Retriever'ın başarısını ölçer. Sorunun cevabı için gereken tüm bilgiler eksiksiz olarak veritabanından çekilebildi mi?
* **Faithfulness (Sadakat):** LLM'in uydurma (Hallucination) yapıp yapmadığını ölçer. Üretilen yanıt yalnızca sunulan belgelere mi dayanıyor?
* **Answer Relevance (Yanıt Uygunluğu):** Üretilen nihai cevabın, kullanıcının asıl sorusunu ne derece tatmin edici şekilde yanıtladığını ölçer.

---

## 💻 Python Entegrasyon Örneği (LCEL + Cohere Rerank)

Aşağıdaki kod, basit bir ChromaDB veritabanı ile Cohere'in yeniden sıralama algoritmasının (Rerank) LangChain Expression Language (LCEL) kullanılarak nasıl birleştirileceğini göstermektedir.

```python
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# API Anahtarları
os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"
os.environ["COHERE_API_KEY"] = "YOUR_COHERE_API_KEY"

# 1. Yükle ve Parçala
loader = TextLoader("data.txt", encoding="utf-8")
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(loader.load())

# 2. Vektör Veritabanı (Base Retriever - k=15)
vectorstore = Chroma.from_documents(documents=chunks, embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

# 3. Cohere Reranker (Sıkıştırma ve En İyi 3'ü Seçme)
compressor = CohereRerank(model="rerank-multilingual-v3.0", top_n=3)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# 4. LLM ve Prompt
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)
prompt = ChatPromptTemplate.from_template("Aşağıdaki bağlamı kullanarak soruyu yanıtla.\nBağlam: {context}\nSoru: {input}")

# 5. Zinciri (Chain) Oluştur ve Çalıştır
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(compression_retriever, document_chain)

# Sonuç
cevap = retrieval_chain.invoke({"input": "Sistem mimarisindeki temel farklar nelerdir?"})
print(cevap['answer'])
```

---
*Bu yapı, karmaşık doküman analizi, müşteri destek asistanları ve kurumsal veri tabanlarında semantik arama projeleri için temel bir iskelet oluşturur.*




