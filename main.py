import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter



load_dotenv()
print("Initializing components...")
embeddings=OpenAIEmbeddings()
llm=ChatOpenAI()

vectorstore=PineconeVectorStore(
  index_name=os.environ['INDEX_NAME'],
  embedding=embeddings
)
retriever=vectorstore.as_retriever(search_kwargs={"k":3})
prompt_template=ChatPromptTemplate.from_template(
"""Answer the question based on the following context:
{context}
Question: {question}
Provide a detailed answer:"""
)
def format_docs(docs):
    """format retrieved documents into single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def create_retrieval_chain_with_lcel ():
      """create a retrieval chain using LCEL(LangChain Expression Language).
      returns a chain that can be invoked with {"question": "..."}
      """
      retrieval_chain=(
           RunnablePassthrough.assign(
                context=itemgetter("question") | retriever | format_docs
                )
           | prompt_template | llm | StrOutputParser()
      )
      return retrieval_chain

if __name__ == '__main__':
    print("Asking question...")
    query="What is pinecone in machine learning?"
    print("\n"+"="*70+"\n")
    print("="*70+"\n")
    chain_with_lcel=create_retrieval_chain_with_lcel()
    response_from_chain=chain_with_lcel.invoke({"question": query})
    print("Answer from chain with LCEL:")
    print(response_from_chain)

    
                                                                                     