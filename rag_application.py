from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text


all_text=open("all_text.txt","r",encoding="utf-8").read()
len(all_text)

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=20)

documents=splitter.create_documents([all_text])

embeddings=OllamaEmbeddings(model="nomic-embed-text",)
vector_store=FAISS.from_documents(documents,embeddings)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)


llm= ChatOllama(model="llama3.2",temperature=0.2)
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser

question = input("Ask a question about the lecture: ")
print(main_chain.invoke(question))