# ---------------- IMPORT LIBRARIES ----------------
import gradio as gr
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

# ---------------- LOAD MODELS ----------------
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/label_encoders.pkl")

lr  = joblib.load("models/lr.pkl")
knn = joblib.load("models/knn.pkl")
dtc = joblib.load("models/dtc.pkl")
rfc = joblib.load("models/rfc.pkl")
svc = joblib.load("models/svc.pkl")

accuracies = joblib.load("models/model_accuracies.pkl")

# ---------------- COLUMN ORDER ----------------
columns = [
    'Age','Business_Travel','Daily_Rate','Department','Distance_From_Home',
    'Education','Education_Field','Environment_Satisfaction','Gender',
    'Hourly_Rate','Job_Involvement','Job_Level','Job_Role','Job_Satisfaction',
    'Marital_Status','Monthly_Income','Monthly_Rate','Num_Companies_Worked',
    'Over_Time','Percent_Salary_Hike','Performance_Rating',
    'Relationship_Satisfaction','Stock_Option_Level',
    'Total_Working_Years','Training_Times_Last_Year','Work_Life_Balance',
    'Years_At_Company','Years_In_Current_Role',
    'Years_Since_Last_Promotion','Years_With_Curr_Manager'
]

num_cols = [
    'Age','Daily_Rate','Distance_From_Home','Hourly_Rate','Monthly_Income',
    'Monthly_Rate','Num_Companies_Worked','Percent_Salary_Hike',
    'Performance_Rating','Total_Working_Years','Training_Times_Last_Year',
    'Years_At_Company','Years_In_Current_Role',
    'Years_Since_Last_Promotion','Years_With_Curr_Manager'
]

# ---------------- PREDICTION FUNCTION ----------------
def predict(*inputs):

    if None in inputs:
        return pd.DataFrame([["Please fill all fields", "", ""]], 
                            columns=["Model", "Prediction", "Accuracy"])

    df = pd.DataFrame([inputs], columns=columns)

    # Encode categorical
    for col in encoders:
        df[col] = encoders[col].transform(df[col])

    # Scale numeric
    df[num_cols] = scaler.transform(df[num_cols])

    lr_pred  = "Attrition" if lr.predict(df)[0] == 1 else "No Attrition"
    knn_pred = "Attrition" if knn.predict(df)[0] == 1 else "No Attrition"
    dtc_pred = "Attrition" if dtc.predict(df)[0] == 1 else "No Attrition"
    rfc_pred = "Attrition" if rfc.predict(df)[0] == 1 else "No Attrition"
    svc_pred = "Attrition" if svc.predict(df)[0] == 1 else "No Attrition"

    results = [
        ["Logistic Regression", lr_pred, round(accuracies.get("Logistic Regression", 0), 3)],
        ["KNN Classifier", knn_pred, round(accuracies.get("KNN Classifier", 0), 3)],
        ["Decision Tree Classifier", dtc_pred, round(accuracies.get("Decision Tree Classifier", 0), 3)],
        ["Random Forest Classifier", rfc_pred, round(accuracies.get("Random Forest Classifier", 0), 3)],
        ["Support Vector Classifier", svc_pred, round(accuracies.get("Support Vector Classifier", 0), 3)]
    ]

    return pd.DataFrame(results, columns=["Model", "Prediction", "Accuracy"])

# ---------------- INPUT COMPONENTS ----------------
inputs = [

    gr.Number(label="Age", value=None, placeholder="Enter Age"),
    gr.Dropdown(list(encoders['Business_Travel'].classes_), label="Business Travel", value=None),
    gr.Number(label="Daily Rate", value=None, placeholder="Enter Daily Rate"),
    gr.Dropdown(list(encoders['Department'].classes_), label="Department", value=None),
    gr.Number(label="Distance From Home", value=None, placeholder="Enter Distance"),
    gr.Dropdown(list(encoders['Education'].classes_), label="Education", value=None),
    gr.Dropdown(list(encoders['Education_Field'].classes_), label="Education Field", value=None),
    gr.Dropdown(list(encoders['Environment_Satisfaction'].classes_), label="Environment Satisfaction", value=None),
    gr.Dropdown(list(encoders['Gender'].classes_), label="Gender", value=None),
    gr.Number(label="Hourly Rate", value=None, placeholder="Enter Hourly Rate"),
    gr.Dropdown(list(encoders['Job_Involvement'].classes_), label="Job Involvement", value=None),
    gr.Dropdown(list(encoders['Job_Level'].classes_), label="Job Level", value=None),
    gr.Dropdown(list(encoders['Job_Role'].classes_), label="Job Role", value=None),
    gr.Dropdown(list(encoders['Job_Satisfaction'].classes_), label="Job Satisfaction", value=None),
    gr.Dropdown(list(encoders['Marital_Status'].classes_), label="Marital Status", value=None),
    gr.Number(label="Monthly Income", value=None, placeholder="Enter Monthly Income"),
    gr.Number(label="Monthly Rate", value=None, placeholder="Enter Monthly Rate"),
    gr.Number(label="Num Companies Worked", value=None, placeholder="Enter Number"),
    gr.Dropdown(list(encoders['Over_Time'].classes_), label="Over Time", value=None),
    gr.Number(label="Percent Salary Hike", value=None, placeholder="Enter Percentage"),
    gr.Number(label="Performance Rating", value=None, placeholder="Enter Rating"),
    gr.Dropdown(list(encoders['Relationship_Satisfaction'].classes_), label="Relationship Satisfaction", value=None),
    gr.Dropdown(list(encoders['Stock_Option_Level'].classes_), label="Stock Option Level", value=None),
    gr.Number(label="Total Working Years", value=None, placeholder="Enter Years"),
    gr.Number(label="Training Times Last Year", value=None, placeholder="Enter Count"),
    gr.Dropdown(list(encoders['Work_Life_Balance'].classes_), label="Work Life Balance", value=None),
    gr.Number(label="Years At Company", value=None, placeholder="Enter Years"),
    gr.Number(label="Years In Current Role", value=None, placeholder="Enter Years"),
    gr.Number(label="Years Since Last Promotion", value=None, placeholder="Enter Years"),
    gr.Number(label="Years With Current Manager", value=None, placeholder="Enter Years")
]

output = gr.Dataframe(
    headers=["Model", "Prediction", "Accuracy"],
    datatype=["str", "str", "number"],
    interactive=False
)

# ---------------- CREATE APP ----------------
app = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=output,
    title="Employee Attrition Prediction",
    theme=gr.themes.Glass()
)

# ---------------- LAUNCH ----------------
app.launch()