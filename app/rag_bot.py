import logging
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGBot:
    def __init__(self):
        logger.info("Инициализация RAG-бота...")
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="intfloat/multilingual-e5-base",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )

            self.db = FAISS.load_local(
                "faiss_index",
                self.embeddings,
                allow_dangerous_deserialization=True
            )

            self.llm = Ollama(
                model="mistral",
                base_url="http://ollama:11434",
                temperature=0.3
            )

            self.qa_chain = self._create_qa_chain()

            logger.info("RAG-бот успешно инициализирован")
        except Exception as e:
            logger.error(f"Ошибка инициализации: {str(e)}")
            raise

    def _create_qa_chain(self):
        template = """Ты - бот-ассистент по вселенной Кваркианы, отвечай на вопросы, используя только контекст.
        Отвечай на русском языке.
        Если не знаешь ответ, то скажи "Не знаю".

        Q: Кто был первым владельцем темнолистой рукоядки?
        A: Первым владельцем Темнолистой рукоятки был Геллерт Грин-де-Вальд.

        Q: Кто родители Эдриана Кварка?
        A: Эвелин Кварк и Джонатан Кварк.

        Ты помощник, который сначала размышляет, а потом отвечает. Всегда пиши свои шаги.
        Ответ (по шагам):
        1. Анализ вопроса: [анализ]
        2. Найденная информация: [ключевые факты]
        3. Вывод: [итоговый ответ]

        Контекст: {context}

        Вопрос: {question}:

        Ответ:"""

        qa_prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.db.as_retriever(search_kwargs={"k": 3, "score_threshold": 0.35 }),
            chain_type_kwargs={"prompt": qa_prompt},
            return_source_documents=True
        )

    def ask(self, question):
        try:
            question = str(question).strip()
            if not question:
                return "Вопрос не может быть пустым"

            result = self.qa_chain.invoke({"query": question})

            if not result["source_documents"] or len(result["result"]) < 10:
                print("\nОтвет: Я не нашел достаточно информации для ответа")
                return

            print("\nОтвет:", result["result"])
            if result["source_documents"]:
                print("\nИсточники:")
                for doc in result["source_documents"]:
                    print(f"- {doc.metadata.get('source', 'unknown')}")

            return result["result"]
        except Exception as e:
            logger.error(f"Ошибка обработки вопроса: {str(e)}")
            return "Произошла ошибка при обработке вопроса"

if __name__ == "__main__":
    bot = RAGBot()
    print("RAG Bot")
    print("Введите 'exit' для завершения\n")

    while True:
        try:
            question = input("\n\nВаш вопрос: ").strip()
            if question.lower() in ('exit'):
                break
            if question:
                bot.ask(question)
        except KeyboardInterrupt:
            print("\nЗавершение работы...")
            break
