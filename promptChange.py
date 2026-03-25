import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain import hub

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Get the article
article_path = os.path.join(os.getcwd(), "ML doc.pdf")
loader = PyPDFLoader(article_path)
docs = loader.load_and_split()

# Split the article into chunks of characters
text_splitter = RecursiveCharacterTextSplitter(chunk_size=700)
documents = text_splitter.split_documents(docs)

# Save the chunks to the vector database.
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
vector = FAISS.from_documents(documents, embeddings)
retriever = vector.as_retriever()
# print(retriever.invoke("What is the decoder?"))


# create tool for retrieving documents
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="transformer_search",
    description="Search for information about Machine Learning and its tutorials. \
        For any questions about the transformer architecture and attention mechanism, you must use this tool!",
)

# tool for connecting to the web
search = TavilySearchResults()

# list of tools to be used by the agent
tools = [search, retriever_tool]

# create the llm
from langchain_google_genai import GoogleGenerativeAI

llm = GoogleGenerativeAI(model="gemini-pro", google_api_key=GOOGLE_API_KEY)

# Create the agent
# get the prompt for execution
prompt_template = '''
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Thought: I need to generate a personalized study timetable for a user.
Action: Study Timetable Generation
Action Input: User's free time slots, committed times, and course details and the action to take, can be improvised from [{tool_names}]
Observation: Generated a study timetable based on the provided inputs.
Thought: The generated timetable should include hourly slots, meal times, and other commitments.
Action: Format Adjustment
Action Input: Generated study timetable
Observation: Adjusted the format to include hourly slots, meal times, and other commitments.
Thought: The study timetable should be presented in a user-friendly manner.
Action: Timetable Visualization
Action Input: Adjusted study timetable
Observation: Visualized the study timetable for easy comprehension.
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: The study timetable is now complete and ready for user review.
Final Answer: The final answer is the completed study timetable.

Question: {input}
Thought: {agent_scratchpad}
'''

prompt = PromptTemplate(template=prompt_template, input_variables=['tools', 'tool_names', 'input', 'agent_scratchpad'])
# print(prompt.template)

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent_executer = AgentExecutor(agent=agent, tools=tools, verbose=True)
agent_executer.invoke(
    {"input": "I want to learn Machine Learning and I do lunch at 1 pm, give me a timetable to learn it in 3 months.",
     "chat_history": []})
