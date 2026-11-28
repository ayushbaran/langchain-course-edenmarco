import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":
    print("Ingesting data...")
    loader = UnstructuredLoader(file_path=r"E:\langchain course eden marco\langchain-course-edenmarco\src\langchain_course_edenmarco\mediumblog1.txt", chunking_strategy="basic", max_characters=10000000)
    documents = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Number of chunks: {len(texts)}")
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",api_key=os.environ.get("GOOGLE_API_KEY"))
    
    print("ingesting to Pinecone...")
    PineconeVectorStore.from_documents(texts, embeddings, index_name="rag-gist")
    print("Ingestion complete.")