from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings
from utils.logger import get_logger
from utils.custom_exception import CustomException
import os

logger = get_logger(__name__)

class VectorStoreBuilder:
    def __init__(self, csv_path: str, persist_dir="chroma_db"):
        self.csv_path = csv_path
        self.persist_dir = persist_dir
        self.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        logger.info(f"Initialized VectorStoreBuilder with CSV: {csv_path} and persist dir: {persist_dir}")

    def build_and_save_vectorstore(self):
        try:
            logger.info("🚀 Starting to build vector store...")
            
            if not os.path.exists(self.csv_path):
                raise FileNotFoundError(f"CSV file not found at path: {self.csv_path}")
            
            # Step 1: Load data
            loader = CSVLoader(
                file_path=self.csv_path,
                encoding="utf-8",
                metadata_columns=[]
            )
            data = loader.load()
            logger.info(f"✅ Loaded {len(data)} documents from {self.csv_path}")
            print(f"Loaded {len(data)} documents")

            # Step 2: Split text
            splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
            texts = splitter.split_documents(data)
            logger.info(f"✅ Split into {len(texts)} text chunks")
            print(f"Split into {len(texts)} text chunks")

            # Step 3: Build Chroma vector store
            db = Chroma.from_documents(texts, self.embedding, persist_directory=self.persist_dir)
            db.persist()
            logger.info(f"✅ Vector store built and persisted to {self.persist_dir}")
            print(f"Vector store built and persisted to {self.persist_dir}")

        except Exception as e:
            logger.error(f"❌ Error while building vector store: {str(e)}", exc_info=True)
            print(f"❌ Error while building vector store: {str(e)}")
            raise CustomException("Error while building vector store", e)

    def load_vector_store(self):
        try:
            logger.info(f"📦 Loading vector store from {self.persist_dir}")
            db = Chroma(persist_directory=self.persist_dir, embedding_function=self.embedding)
            logger.info("✅ Vector store loaded successfully")
            return db
        except Exception as e:
            logger.error(f"❌ Failed to load vector store: {str(e)}", exc_info=True)
            raise CustomException("Error while loading vector store", e)
