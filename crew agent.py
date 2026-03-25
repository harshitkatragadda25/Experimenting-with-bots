from langchain_google_genai import ChatGoogleGenerativeAI
from crewai import Agent, Task, Crew, Process
from langchain_community.tools import DuckDuckGoSearchRun


# Set gemini pro as llm
llm = ChatGoogleGenerativeAI(model="gemini-pro",
                             verbose = True,
                             temperature = 0.5,
                             google_api_key="AIzaSyDPUT5IXu4Z5UZXEmbMMPt7HbQd6sdzcDs")


#create searches
tool_search = DuckDuckGoSearchRun()

# Define Agents
news = Agent(
    role='News Finder and Summarizer',
    goal='Find and summarize relative content',
    backstory='Knowledgeable about AI news and relatable content',
    verbose=True,
    allow_delegation=False,
    llm=llm,
    tools=[
        tool_search
      ]
)

# Define Task
task = Task(
    description='Find and summarize the latest and most relevant news on AI',
    agent=news,
    expected_output='The chatbot should summarize and provide latest AI news'
)

# Create a Single Crew
ai_crew = Crew(
    agents=[news],
    tasks=[task],
    verbose=True,
    process=Process.sequential
)

# Execution Flow
print("Crew: Working on AI news")
news_output = ai_crew.kickoff()