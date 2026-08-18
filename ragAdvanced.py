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

# API Anahtarlarını Ayarlayın
os.environ["GOOGLE_API_KEY"] = "API_KEY"
os.environ["COHERE_API_KEY"] = "API_KEY"

def run_advanced_rag():
    # 1. Veriyi Yükleme ve Parçalama
    loader = TextLoader("cities_skylines_wiki.txt", encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    # 2. Vektör Veritabanı (Base Retriever - Geniş Arama Ağı)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    
    # DİKKAT: Vektör aramasında k=15 diyerek ağı geniş tutuyoruz
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

    # 3. Cohere Reranker (Sıkıştırma ve Yeniden Sıralama)
    # rerank-multilingual-v3.0 modeli Türkçe dahil çok dilli harika sonuç verir
    compressor = CohereRerank(model="rerank-multilingual-v3.0", top_n=3)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

    # 4. LLM ve Prompt Tanımlama (LCEL Zinciri)
    llm = ChatGoogleGenerativeAI(model="gemini-3.7-flash", temperature=0.3)
    
    prompt = ChatPromptTemplate.from_template("""Aşağıdaki bağlamı kullanarak soruyu yanıtla.
    Eğer bağlamda bilgi yoksa uydurma.
    
    Bağlam: {context}
    
    Soru: {input}""")

    # 5. Zinciri Oluştur ve Çalıştır
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(compression_retriever, document_chain)

    soru = "Cities Skyline 1 ile alakalı karşılaştırma var mı?"
    print("\n🔍 Reranker ile en doğru belgeler süzülüyor...")
    
    cevap = retrieval_chain.invoke({"input": soru})

    print("-" * 70)
    print(f"💡 YANIT:\n{cevap['answer']}")
    print("-" * 70)

if __name__ == "__main__":
    run_advanced_rag()