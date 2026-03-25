import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

import streamlit as st

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Allow user to upload PDFs
uploaded_files = st.file_uploader("Upload one or more PDF files (optional)", type="pdf", accept_multiple_files=True)

# Check if any files were uploaded
if uploaded_files:
    # Process each uploaded PDF
    for uploaded_file in uploaded_files:
        # Get the article from uploaded file
        loader = PyPDFLoader(uploaded_file)
        docs = loader.load_and_split()

        # Split the article into chunks of characters
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=700)
        documents = text_splitter.split_documents(docs)

        # Save the chunks to the vector database.
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vector = FAISS.from_documents(documents, embeddings)
        retriever = vector.as_retriever()
        # print(retriever.invoke("What is the decoder?"))

        # Create tool for retrieving documents
        retriever_tool = create_retriever_tool(
            retriever=retriever,
            name="transformer_search",
            description="Search for information about transformers in AI and attention mechanism. \
                For any questions about the transformer architecture and attention mechanism, you must use this tool!",
        )

        # Tool for connecting to the web
        search = TavilySearchResults()

        # List of tools to be used by the agent
        tools = [search, retriever_tool]

# Allow user to input query
user_query = st.text_input("Enter your query:")

if st.button("Get Answer"):
    if uploaded_files:
        # Create the LLM
        from langchain_google_genai import GoogleGenerativeAI
        llm = GoogleGenerativeAI(model="gemini-pro", google_api_key=GOOGLE_API_KEY)

        # Create the agent
        # Get the prompt for execution
        prompt = hub.pull("hwchase17/react")
        # print(prompt.template)

        agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

        # Invoke the agent with user's query
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        answer = agent_executor.invoke({"input": user_query, "chat_history": []})

        # Display the answer
        st.write("Answer:", answer)
    else:
        st.write("Please upload PDF files to enable this feature.")
