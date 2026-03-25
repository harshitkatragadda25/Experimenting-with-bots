import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_google_genai import GoogleGenerativeAI
from langchain import hub

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

#Get the article
article_path = os.path.join(os.getcwd(), "NIPS-2017-attention-is-all-you-need-Paper.pdf")
loader = PyPDFLoader(article_path)
docs = loader.load_and_split()

#Split the article into chunks of characters
text_splitter = RecursiveCharacterTextSplitter(chunk_size=700)
documents = text_splitter.split_documents(docs)

#Save the chunks to the vector database.
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vector = FAISS.from_documents(documents, embeddings)
retriever = vector.as_retriever()
#print(retriever.invoke("What is the decoder?"))


# create tool for retrieving documents
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="transformer_search",
    description="Search for information about transformers in AI and attention mechanism. \
        For any questions about the transformer architecture and attention mechanism, you must use this tool!",
)


# tool for connecting to the web
search = TavilySearchResults()

# list of tools to be used by the agent
tools = [search, retriever_tool]

# create the llm
llm = GoogleGenerativeAI(model="gemini-pro", google_api_key=GOOGLE_API_KEY)

#Create the agent
# get the prompt for execution
prompt = hub.pull("hwchase17/react")
#print(prompt.template)

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent_executer = AgentExecutor(agent=agent, tools=tools, verbose=True)
agent_executer.invoke({"input":"What is this paper 'NIPS-2017-attention-is-all-you-need-Paper.pdf' all about?", "chat_history": []})
#agent_executer.invoke({"input":"I want to learn Machine Learning and I do lunch at 1 pm, give me a timetable to learn it in 2 weeks", "chat_history": []})