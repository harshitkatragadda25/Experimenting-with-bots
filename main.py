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
email_author = Agent(
    role='Customer Service Representative',
    goal='Assist customers with inquiries and requests related to our various services',
    backstory='Knowledgeable about all our company offerings and committed to resolving customer issues efficiently and courteously',
    verbose=True,
    allow_delegation=False,
    llm=llm,
    tools=[
        tool_search
      ]
)

# Define Task

# Define Task
email_task = Task(
   description='''.Assist the customer with a request related to our [Service Name] service. This might involve answering questions, processing orders, or providing troubleshooting steps.

  Examples of customer requests could include:
    * How do I place an order for [Product Name]?
    * I'm having trouble logging in to my account. Can you help?
    * What are the return policies for your products?''',
    agent=email_author,
    expected_output='The chatbot should provide clear and helpful responses to the customers inquiry, resolving their issue or directing them to the appropriate resources'
)


# Create a Single Crew
email_crew = Crew(
    agents=[email_author],
    tasks=[email_task],
    verbose=True,
    process=Process.sequential
)

# Execution Flow
print("Crew: Working on Email Task")
emails_output = email_crew.kickoff()