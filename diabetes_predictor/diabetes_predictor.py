import pickle
import pandas as pd
import json


def encode_smoking_history(value):
    dummy_cols = [
        'smoking_history_current',
        'smoking_history_ever',
        'smoking_history_former',
        'smoking_history_never',
        'smoking_history_not current'
    ]
    # Initialize all as 0
    encoded = {col: 0 for col in dummy_cols}
    
    # Set the corresponding dummy to 1 based on input value
    col_name = f'smoking_history_{value}'
    if col_name in encoded:
        encoded[col_name] = 1
    else:
        # Handle unexpected values if needed
        pass
    
    return encoded


# 1. Load saved objects
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)  # assume this is a dict: {col_name: LabelEncoder()}


with open('num.pkl', 'rb') as f:
    numerical_cols = pickle.load(f)

with open('encode.pkl', 'rb') as f:
    encode_cols = pickle.load(f)
 

input_dict = {
    'gender': 'Female',
    'age': 45,
    'hypertension': 1,
    'heart_disease': 0,
    'bmi': 28.4,
    'HbA1c_level': 5.7,
    'blood_glucose_level': 140,
    'smoking_history': 'never'
}


def get_user_input(*args, **kwargs):
    input_dict = {}

    # Define expected data types for each field
    fields = {
        'gender': str,
        'age': int,
        'hypertension': int,
        'heart_disease': int,
        'bmi': float,
        'HbA1c_level': float,
        'blood_glucose_level': int,
        'smoking_history': str
    }

    # Define prompts with proper capitalization and guidance
    prompts = {
        'gender': "Enter Gender (e.g., Female, Male): ",
        'age': "Enter Age (years): ",
        'hypertension': "Hypertension (1 for Yes, 0 for No): ",
        'heart_disease': "Heart Disease (1 for Yes, 0 for No): ",
        'bmi': "Enter BMI (e.g., 28.4): ",
        'HbA1c_level': "Enter HbA1c level (e.g., 5.7): ",
        'blood_glucose_level': "Enter Blood Glucose Level (e.g., 500): ",
        'smoking_history': "Enter Smoking History (never, current, former, etc.): "
    }

    for key, dtype in fields.items():
        while True:
            user_input = input(prompts[key])
            try:
                # Convert input to correct type
                if dtype == int:
                    value = int(user_input)
                elif dtype == float:
                    value = float(user_input)
                else:
                    # For string, keep original capitalization
                    value = user_input.strip()
                input_dict[key] = value
                break
            except ValueError:
                print(f"Invalid input type. Please enter a value of type {dtype.__name__}.")
    json_string = json.dumps(input_dict)
    return json_string

def get_user_input2(*args, **kwargs):
    input_dict = {}

    # Define expected data types for each field
    fields = {
        'gender': str,
        'age': int,
        'hypertension': int,
        'heart_disease': int,
        'bmi': float,
        'HbA1c_level': float,
        'blood_glucose_level': int,
        'smoking_history': str
    }

    # Define prompts with proper capitalization and guidance
    prompts = {
        'gender': "Enter Gender (e.g., Female, Male): ",
        'age': "Enter Age (years): ",
        'hypertension': "Hypertension (1 for Yes, 0 for No): ",
        'heart_disease': "Heart Disease (1 for Yes, 0 for No): ",
        'bmi': "Enter BMI (e.g., 28.4): ",
        'HbA1c_level': "Enter HbA1c level (e.g., 5.7): ",
        'blood_glucose_level': "Enter Blood Glucose Level (e.g., 500): ",
        'smoking_history': "Enter Smoking History (never, current, former, etc.): "
    }

    for key, dtype in fields.items():
        while True:
            user_input = input(prompts[key])
            try:
                # Convert input to correct type
                if dtype == int:
                    value = int(user_input)
                elif dtype == float:
                    value = float(user_input)
                else:
                    # For string, keep original capitalization
                    value = user_input.strip()
                input_dict[key] = value
                break
            except ValueError:
                print(f"Invalid input type. Please enter a value of type {dtype.__name__}.")
    return input_dict



def diabetes_predictor(input_dict):

    try:
        input_dict = json.loads(input_dict)
    except json.JSONDecodeError:
        return "Invalid input format. Please provide a valid JSON string."

    # Pop the original categorical feature
    smoking_val = input_dict.pop('smoking_history')

    # Add encoded dummy columns
    input_dict.update(encode_smoking_history(smoking_val))

    input_df = pd.DataFrame([input_dict])

    input_df[encode_cols] = label_encoders.transform(input_df[encode_cols])[0]

    # 4. Scale numerical columns
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # 5. Predict using your trained model
    prediction = model.predict(input_df)

    output = 'Prediction: ' + 'Diabetic' if prediction[0] == 1 else 'Not Diabetic'

    # print(output)

    return output

def diabetes_predictor2(*args,**kwargs):

    input_dict = get_user_input2()

    # Pop the original categorical feature
    smoking_val = input_dict.pop('smoking_history')

    # Add encoded dummy columns
    input_dict.update(encode_smoking_history(smoking_val))

    input_df = pd.DataFrame([input_dict])

    input_df[encode_cols] = label_encoders.transform(input_df[encode_cols])[0]

    # 4. Scale numerical columns
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

    # 5. Predict using your trained model
    prediction = model.predict(input_df)

    output = 'Prediction: ' + 'Diabetic' if prediction[0] == 1 else 'Not Diabetic'

    # print(output)

    return output

if __name__ == '__main__':
    data = get_user_input()
    print(diabetes_predictor(data))
    # Example usage:
    
    print(data)