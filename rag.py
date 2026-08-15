# Gerekli kütüphaneleri kurmak için terminalde çalıştırın:
# pip install langchain langchain-chroma langchain-huggingface langchain-google-genai sentence-transformers

import os
import shutil
import hashlib
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Google API anahtarınızı ortam değişkeni olarak ayarlayın
os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY"

def get_file_hash(filepath):
    """
    Dosyanın içeriğini okuyarak MD5 formatında eşsiz bir kimlik (hash) oluşturur.
    Eğer dosyanın içindeki tek bir harf bile değişirse, bu hash değeri tamamen farklı çıkacaktır.
    """
    hasher = hashlib.md5()
    with open(filepath, 'rb') as afile:
        buf = afile.read()
        hasher.update(buf)
    return hasher.hexdigest()

def run_rag_pipeline():
    file_path = "cities_skylines_wiki.txt"
    db_path = "./chroma_db"
    hash_path = os.path.join(db_path, "source_hash.txt")
    
    if not os.path.exists(file_path):
        print(f"HATA: '{file_path}' bulunamadı.")
        return

    # 1. Mevcut dosyanın anlık hash (özet) değerini hesapla
    current_hash = get_file_hash(file_path)
    
    print("🧠 Embedding modeli yükleniyor...")
    # Embedding modelini her iki senaryoda da kullanacağımız için baştan tanımlıyoruz
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 2. Veri Değişimi Kontrolü (Cache Invalidation Mantığı)
    needs_update = True
    
    # Eğer DB klasörü ve hash kayıt dosyamız varsa, içeriği kontrol et
    if os.path.exists(db_path) and os.path.exists(hash_path):
        with open(hash_path, "r") as f:
            saved_hash = f.read().strip()
            
        # Eğer okunan dosyanın hash'i ile önceki hash aynıysa güncellemeye gerek yok
        if current_hash == saved_hash:
            needs_update = False

    # 3. Veritabanını Yönet (Oku veya Yeniden Oluştur)
    if not needs_update:
        print("✅ Dosyada bir değişiklik yok. Mevcut Vektör Veritabanı hızlıca yükleniyor...")
        # from_documents KULLANMADAN, sadece var olanı okuma modunda başlatıyoruz
        vectorstore = Chroma(
            persist_directory=db_path, 
            embedding_function=embeddings
        )
    else:
        print("🔄 Kaynak dosya güncellenmiş (veya ilk kez çalışıyor). Vektör Veritabanı yeniden oluşturuluyor...")
        
        # Eğer eski ve geçersiz bir DB klasörü varsa çakışmayı önlemek için önce tamamen sil
        if os.path.exists(db_path):
            shutil.rmtree(db_path)
            
        # Veriyi yükle ve parçala
        print("📄 Makale okunuyor ve parçalanıyor...")
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # Yeni veritabanını oluştur ve diske kaydet
        print("💾 Yeni veriler ChromaDB'ye kaydediliyor...")
        vectorstore = Chroma.from_documents(
            documents=chunks, 
            embedding=embeddings,
            persist_directory=db_path
        )
        
        # Gelecekteki kontroller için yeni hash değerini DB klasörünün içine kaydet
        with open(hash_path, "w") as f:
            f.write(current_hash)

    # 4. Geri Çağırıcı (Retriever) Oluşturma
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 5. Büyük Dil Modeli (LLM) Tanımlama 
    # Not: Hata payını azaltmak ve kotayı korumak için max_retries eklendi
    llm = ChatGoogleGenerativeAI(model="gemini-3.7-flash", temperature=0.3, max_retries=2)
    
    prompt_template = """
    Sen uzman bir asistansın. Sadece aşağıdaki bağlamda (context) verilen bilgileri kullanarak soruyu cevapla.
    Eğer bağlamda sorunun cevabı yoksa "Bu bilgi makalede yer almıyor" de. Kendi bilgini ekleme.
    
    Bağlam:
    {context}
    
    Soru: {question}
    
    Cevap:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # 6. Soru Sorma Süreci
    question = "Cities Skyline 1 ile alakalı karşılaştırma var mı?"
    print(f"\n❓ Soru: {question}")
    
    print("🔍 İlgili bölümler aranıyor...\n")
    relevant_docs = retriever.invoke(question)
    
    print("📑 Bulunan İlgili Parçalar (Context):")
    for i, doc in enumerate(relevant_docs, 1):
        cleaned_content = doc.page_content.replace('\n', ' ')
        print(f"  Parça {i}: {cleaned_content[:100]}...") 
        
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])

    print("\n🤖 LLM makaledeki verileri analiz edip cevap üretiyor...\n")
    chain = prompt | llm
    answer = chain.invoke({"context": context_text, "question": question})
    
    print("-" * 70)
    print(f"💡 YANIT:\n{answer.content}")
    print("-" * 70)

if __name__ == "__main__":
    run_rag_pipeline()