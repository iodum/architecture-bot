from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from pathlib import Path

def search(query):
    index_path = Path("faiss_index")
    if not (index_path / "index.faiss").exists():
        raise FileNotFoundError("Индекс не найден. Сначала выполните build_index.py")

    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")
    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    results = db.similarity_search(query, k=5)
    for i, doc in enumerate(results, 1):
        print(f"\n{'═'*50}\nРезультат #{i}")
        print(f"Файл: {doc.metadata['source']}")
        print(f"\n{doc.page_content}\n")

if __name__ == "__main__":
    print("Поисковая система готова (для выхода введите 'exit')")
    while True:
        try:
            query = input("\nВаш запрос: ").strip()
            if query.lower() in ['exit', 'quit']:
                break
            if query:
                search(query)
            else:
                print("Введите непустой запрос")
        except Exception as e:
            print(f"Ошибка: {str(e)}")
