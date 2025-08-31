from langchain.tools import Tool
from pydantic import BaseModel
from diabetes_predictor.diabetes_predictor import diabetes_predictor, get_user_input, diabetes_predictor2
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType

# class PriceCheckInput(BaseModel):
#     product_name: str

# def check_price(data: PriceCheckInput) -> str:
#     return f"The current price of {data} is $1,299."

# class UserInput(BaseModel):
#     user_input: str

# def user_input(data: UserInput) -> str:
#     user_input = get_user_input()
    
#     return f"{data.user_input} is a valid input."


# price_tool = Tool.from_function(
#     func=check_price,
#     name="check_price",
#     description="Check the price of a product by name.",
#     args_schema=PriceCheckInput
# )


get_user_input_tool = Tool(
    name="GetUserInput",
    func=get_user_input,
    description="Prompts user for patient health data and returns it as a dictionary."
)

diabetes_predictor_tool = Tool(
    name="DiabetesPredictor",
    func=diabetes_predictor,
    description=(
        "Takes patient health data as a JSON input and returns whether the patient is Diabetic or Not Diabetic."
        "Expected fields: 'gender' (Male or Female), 'age' (int), 'hypertension' (0 or 1), "
        "'heart_disease' (0 or 1), bmi (float), 'HbA1c_level' (float), "
        "'blood_glucose_level' (int), 'smoking_history' (str)."
    )
)

diabetes_predictor_tool2 = Tool(
    name="DiabetesPredictor",
    func=diabetes_predictor2,
    description="Take keyword: 'Prediction' as input and returns whether the patient is Diabetic or Not Diabetic."
)




# llm = Ollama(model="hf.co/Qwen/Qwen1.5-7B-Chat-GGUF:Q4_K_M")
llm = Ollama(model="deepseek-r1:latest")


memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)



# agent = initialize_agent(
#     tools=[price_tool],  # Add more tools as needed
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     memory=memory,
#     verbose=True
# )


# response = agent.run("Can you tell me the price of the HP Spectre x360?")
# print(response)


# List of tools available to the agent
tools = [diabetes_predictor_tool2]

# Initialize agent
agent = initialize_agent(
    tools=tools,
    llm=llm,  # or any LLM you are using
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Run the agent
agent.run("Can you check if the patient is diabetic?")