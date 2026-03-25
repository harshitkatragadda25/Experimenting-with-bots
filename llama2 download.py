from langchain_community.llms import LlamaCpp
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Load the LlamaCpp language model, adjust GPU usage based on your hardware
llm = LlamaCpp(
    model_path="models/llama 2 7b chat/llama-2-7b-chat.Q4_0.gguf",
    n_gpu_layers=1,
    n_batch=1,  # Batch size for model processing
    verbose=True,  # Enable detailed logging for debugging
)

# Define the prompt template with a placeholder for the question
template = """
Question: {question}

Answer:
"""
prompt = PromptTemplate(template=template, input_variables=["question"])

# Create an LLMChain to manage interactions with the prompt and model
llm_chain = prompt | llm

print("Chatbot initialized, ready to chat...")
answer = llm_chain.invoke("What is the speed of light?")
print(answer.content)
print("Completed!")