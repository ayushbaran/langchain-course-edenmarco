from operator import itemgetter
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

print("Initializing components...")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", api_key=os.environ.get("GOOGLE_API_KEY"))
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=os.environ.get("GOOGLE_API_KEY"))
vector_store = PineconeVectorStore(embedding=embeddings, index_name="rag-gist")

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
        Answer the question based on the context below. If the answer is not contained within the text below, say "I don't know".
        Context: {context}
        Question: {question}
    """)

def create_retrieval_chain_with_lcel():
    """
        Create a retrieval chain using LCEL (Langchain Expression Language).
        Returns a chain that can be invoked with {"question": "..."}
    """
    # TODO: Define the retrieval chain using LCEL and what is RunnablePassthrough doing
    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

def format_docs(docs):
    """Format retrieved documents into a string for the prompt."""
    return "\n\n".join([doc.page_content for doc in docs])

if __name__ == "__main__":
    print("Starting RAG process...")
    question = "What is the main topic of the blog post?"
    # docs = retriever.invoke(question)
    # context = format_docs(docs)
    
    # messages = [
    #     SystemMessage(content="You are a helpful assistant."),
    #     HumanMessage(content=prompt_template.format(context=context, question=question))
    # ]
    
    # response = llm.invoke(messages)
    # print("Response:", response.content)
    
    
    print("WITH LCEL:")
    retrieval_chain = create_retrieval_chain_with_lcel()
    result_with_lcel = retrieval_chain.invoke({"question": question})
    print("Response:", result_with_lcel)