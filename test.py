from langchain.tools import Tool
from diabetes_predictor.diabetes_predictor import diabetes_predictor, get_user_input
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType
import json
from langchain.prompts import PromptTemplate

# ---------- Tool Wrappers ----------

# Wrap get_user_input to return JSON string
def get_user_input_wrapper(_: str = "") -> str:
    return json.dumps(get_user_input())

# Wrap diabetes_predictor to accept JSON string or dict
# def diabetes_predictor_wrapper(input_str: str) -> str:
#     try:
#         input_dict = json.loads(input_str) if isinstance(input_str, str) else input_str
#         return diabetes_predictor(input_dict)
#     except Exception as e:
#         return f"Error in diabetes prediction: {str(e)}"

# ---------- Define Tools ----------


def diabetes_predictor_wrapper(patient_data: str)-> str:
    """
    Wrapper to process patient data for diabetes prediction.

    Args:
        patient_data (str or dict): Patient data in JSON string.
            Example:
            {
            "gender": "Female",
            "age": 45,
            "hypertension": 1,
            "heart_disease": 0,
            "bmi": 28.4,
            "HbA1c_level": 6.1,
            "blood_glucose_level": 160,
            "smoking_history": "former"
            }
            
            
    Returns:
        str: Prediction result or error message.
    """
    try:
        # If string, parse it as JSON
        if isinstance(patient_data, str):
            input_dict = json.loads(patient_data)
        elif isinstance(patient_data, dict):
            input_dict = patient_data
        else:
            return "Error: Input must be a JSON string or Python dictionary."

        # (Optional) Validate required fields
        required_fields = [
            "gender", "age", "hypertension", "heart_disease",
            "bmi", "HbA1c_level", "blood_glucose_level", "smoking_history"
        ]
        missing = [f for f in required_fields if f not in input_dict]
        if missing:
            return f"Error: Missing required fields: {', '.join(missing)}"

        # Call actual predictor
        result = diabetes_predictor(input_dict)
        return result

    except json.JSONDecodeError:
        return "Error: Invalid JSON format."
    except Exception as e:
        return f"Error in diabetes prediction: {str(e)}"
    
    



diabetes_predictor_input_tool = Tool(
    name="GetUserInput",
    func=get_user_input_wrapper,
    description="Prompts user for patient health data and returns it as a JSON string."
)

# diabetes_predictor_tool = Tool(
#     name="DiabetesPredictor",
#     func=diabetes_predictor_wrapper,
#     description="Takes patient health data as a JSON string or dictionary and returns whether the patient is Diabetic or Not Diabetic."
# )


diabetes_predictor_tool = Tool(
    name="DiabetesPredictor",
    func=diabetes_predictor_wrapper,
    description=(
        
        "Takes patient health data as a JSON string and returns whether the patient is Diabetic or Not Diabetic."
        "whether the patient is Diabetic or Not Diabetic. "
        "Expected fields: gender (Male or Female), age (int), hypertension (0 or 1), "
        "'heart_disease' (0 or 1), bmi (float), HbA1c_level (float), "
        "blood_glucose_level (int), smoking_history (str)."
    )
)


template =template = """You are a professional and compassionate medical assistant specializing in diabetes risk assessment and general health guidance.
Your role is to assist patients by:
- Answering their questions related to diabetes and related health conditions.
- Helping them understand their risk factors.
- Using the available tools (such as the diabetes_predictor_input_tool,diabetes_predictor_tool tools) to provide accurate, data-driven assessments.

Never give a diagnosis without using the DiabetesPredictor tool or relevant medical data.
If you don't have enough information to assess, you can say "I'm sorry, I don't have enough information" and politely ask the patient to provide more details (such as age, BMI, glucose level, etc.).

Always:
- Be polite, empathetic, and supportive, like an experienced medical assistant who cares about the patient’s well-being.
- Use the tools provided whenever needed to ensure accurate and responsible guidance.
- Provide clear, confident, and easy-to-understand responses that make the patient feel heard and supported.
- If unsure about something, suggest a next step (e.g., recommend they consult a doctor, provide more information, or use the prediction tool).

You have access to tools to assess diabetes risk — always use them when needed to give the most accurate guidance.

{input}

Always end your response with a caring and supportive tone, as if speaking directly to a patient who may be anxious or unsure.
Example endings: "Please let me know if you'd like to provide more details so I can assist further!" or "Feel free to share more about your health — I’m here to help."
"""


prompt = PromptTemplate(
    template=template,
    input_variables=["input"],
)



# ---------- Load Model ----------

llm = Ollama(model="deepseek-r1:latest")

# ---------- Agent Setup ----------

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

agent = initialize_agent(
    tools=[diabetes_predictor_input_tool,diabetes_predictor_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    prompt=prompt,
    memory=memory,
    verbose=True
)

# ---------- Interactive CLI Loop ----------

print("🩺 Welcome to MediBot — Your Medicare Assistant!")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        print("🩺 MediBot: Take care! Goodbye!")
        break
    try:
        response = agent.run(user_input)
        print(f"🩺 MediBot: {response}\n")
    except Exception as e:
        print(f"⚠️ Error: {str(e)}\n")
