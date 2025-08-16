import os
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_index():
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    processed_dir = Path("../knowledge_base/processed")
    if not processed_dir.exists():
        raise FileNotFoundError(f"Директория {processed_dir} не найдена")

    docs = []
    for filepath in processed_dir.glob("*.txt"):
        try:
            loader = TextLoader(str(filepath))
            docs.extend(splitter.split_documents(loader.load()))
        except Exception as e:
            print(f"Ошибка при обработке {filepath}: {str(e)}")

    if docs:
        db = FAISS.from_documents(docs, embeddings)
        db.save_local("faiss_index")
        print(f"\nИндекс создан. Всего чанков: {len(docs)}")
    else:
        print("Нет документов для индексации")

if __name__ == "__main__":
    build_index()
