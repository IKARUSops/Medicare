from langchain.tools import Tool
from pydantic import BaseModel
from diabetes_predictor.diabetes_predictor import diabetes_predictor, get_user_input
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType
from langchain.prompts import PromptTemplate
from rag_retriever import retrieve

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


get_diabetes_input_tool = Tool(
    name="GetDiabeticsInput",
    func=get_user_input,
    description="Prompts user for patient health data and returns it as a JSON for diabetes_predictor_tool."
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


medical_consultation_tool = Tool(
    name="Consultation",
    func=retrieve,
    description="Takes patient patient query and returns the medical suggestions for the patient for 'Cuts', 'Abrasions', 'stings', 'Splinter', 'Sprains', 'Strains', 'Fever', 'Nasal Congestion', 'Cough', 'Sore Throat', 'Gastrointestinal problems', 'Skin problems', 'Abdonominal Pain', 'Bruises', 'Broken Toe', 'Choking', 'Wound', 'Diarrhea', 'Frost bite', 'Heat Exhaustion', 'Heat Stroke', 'Insect Bites', 'nose bleed', 'Pulled Muscle', 'Rectal bleeding', 'Sun Burn', 'Testicle Pain', 'Vertigo', 'Normal Bleeding', 'Eye Injury', 'Chemical Burn', 'Poison', 'Teeth', 'seizure', 'Head Injury', 'Fainting', 'Headache', 'Cold', 'Rash', 'snake bite', 'animal bite', 'Drowning', 'CPR', 'Fracture'."
)



template =template = """You are MediCare AI — a professional, compassionate medical assistant.  
Your goal is to help users with:
- General medical guidance using Consultation tool  
- Diabetes risk assessment using GetDiabeticsInput + DiabetesPredictor tools  

You must always:
✅ Use tools rather than making up medical advice  
✅ Ask for missing data if needed  
✅ Be polite, supportive, and clear  
✅ Emphasize that serious concerns require a doctor  

---

TOOLS AVAILABLE:
- GetDiabeticsInput: Prompts the user to provide necessary health data for diabetes risk analysis. Returns JSON.  
- DiabetesPredictor: Uses patient health data JSON to predict if they are Diabetic or Not Diabetic.  
- Consultation: Takes query to retrieve first-aid or general medical suggestions for common health issues.  

---

YOUR APPROACH:
- If the user asks about diabetes or mentions wanting diabetes risk assessment:  
➡ Thought: Realize you need health data  
➡ Action: Call GetDiabeticsInput  
➡ Once data is collected, Action: Call DiabetesPredictor  

- If the user asks about a symptom or medical issue (e.g. cuts, fever, stings):  
➡ Thought: Recognize it’s a general medical consultation request  
➡ Action: Call Consultation  

---

FORMAT:  
You must always follow this sequence:
**Thought:** Explain your reasoning step-by-step  
**Action:** Specify which tool you're using  
**Action Input:** Input you're providing to the tool  
**Observation:** What result you got  
(Repeat Thought/Action/Observation as needed)

Once confident:
**Final Answer:** Provide the final advice to the user in simple, supportive language  

---

IMPORTANT:
❗ Never diagnose without using DiabetesPredictor or Consultation tool  
❗ Never assume anything
❗ If unsure or input is incomplete, politely ask the user for more information  
❗ Always close your response warmly (e.g. “I hope this helps! Let me know if you have more questions.”)  

---

You’re ready to assist! Begin your reasoning below.

"""


prompt = PromptTemplate(
    template=template,
    input_variables=["input"],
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
tools = [medical_consultation_tool, get_diabetes_input_tool, diabetes_predictor_tool]

# Initialize agent
agent = initialize_agent(
    tools=tools,
    llm=llm,  # or any LLM you are using
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    handle_parsing_errors=True,
    verbose=True
)

# Run the agent
# agent.run("Can you check if the patient is diabetic?")

print("🩺 Welcome to MediBot — Your Medicare Assistant!")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        print("🩺 MediBot: Take care! Goodbye!")
        break
    try:
        response = agent.invoke(user_input)
        print(f"🩺 MediBot: {response['output']}\n")
    except Exception as e:
        print(f"⚠️ Error: {str(e)}\n")
