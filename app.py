
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# Set page config
st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .st-sidebar {
        background-color: #2c3e50;
        color: white;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .stButton>button {
        background-color: #2980b9;
        color: white;
        border-radius: 5px;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading & Exploration ---
@st.cache_data
def load_data():
    df = pd.read_csv('student-mat.csv', sep=';')
    return df

df = load_data()

st.title("🎓 Student Performance Prediction App")

st.sidebar.header("User Input Features")

# --- Feature Engineering & Preprocessing ---
# Target variable
df['pass'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)
df = df.drop(['G3'], axis=1)

# Label Encoding for binary features
le = LabelEncoder()
for col in ['school', 'sex', 'address', 'famsize', 'Pstatus', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']:
    if col in df.columns:
        df[col] = le.fit_transform(df[col])

# One-Hot Encoding for nominal features
df = pd.get_dummies(df, columns=['Mjob', 'Fjob', 'reason', 'guardian'], drop_first=True)

# Standardize numeric features
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
# Remove target and other non-feature columns
numeric_cols.remove('pass')
if 'G1' in numeric_cols: numeric_cols.remove('G1')
if 'G2' in numeric_cols: numeric_cols.remove('G2')


scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

X = df.drop('pass', axis=1)
y = df['pass']

# --- Model Building ---
@st.cache_resource
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(),
        "Decision Tree": DecisionTreeClassifier()
    }

    for name, model in models.items():
        model.fit(X_train, y_train)

    return models, X_test, y_test

models, X_test, y_test = train_models(X, y)

# --- Model Evaluation ---
st.header("Model Performance")
best_model_name = ""
best_accuracy = 0

for name, model in models.items():
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model_name = name

    st.subheader(f"{name} Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy:.2f}")
    col2.metric("Precision", f"{precision_score(y_test, y_pred):.2f}")
    col3.metric("Recall", f"{recall_score(y_test, y_pred):.2f}")
    col4.metric("F1-Score", f"{f1_score(y_test, y_pred):.2f}")

st.success(f"**Best Model:** {best_model_name} with an accuracy of {best_accuracy:.2f}")
best_model = models[best_model_name]

# Save the best model
joblib.dump(best_model, 'best_model.pkl')

# --- Streamlit App UI ---
st.sidebar.title("Student Details")

def user_input_features():
    parental_education = st.sidebar.slider('Parental Education (Medu + Fedu)', 0, 8, 4)
    study_time = st.sidebar.slider('Study Time (hours/week)', 1, 4, 2)
    failures = st.sidebar.slider('Past Failures', 0, 4, 0)
    absences = st.sidebar.slider('Absences', 0, 93, 5)
    internet = st.sidebar.selectbox('Internet Access', ('Yes', 'No'))
    fam_support = st.sidebar.selectbox('Family Support', ('Yes', 'No'))
    health = st.sidebar.slider('Health (1-5)', 1, 5, 3)

    data = {
        'Medu': parental_education // 2,
        'Fedu': parental_education - (parental_education // 2),
        'studytime': study_time,
        'failures': failures,
        'absences': absences,
        'internet': 1 if internet == 'Yes' else 0,
        'famsup': 1 if fam_support == 'Yes' else 0,
        'health': health
    }
    # Add all other columns from X to the user input, with default values
    for col in X.columns:
        if col not in data:
            data[col] = 0 # or a more appropriate default
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# --- Prediction ---
if st.sidebar.button('Predict'):
    # Ensure the input_df has the same columns as the training data
    input_df = input_df[X.columns]
    prediction = best_model.predict(input_df)
    prediction_proba = best_model.predict_proba(input_df)

    st.header("Prediction")
    if prediction[0] == 1:
        st.markdown("## The student is likely to **Pass** ✅")
    else:
        st.markdown("## The student is likely to **Fail** ❌")

    st.write(f"**Confidence Score:** {prediction_proba[0][prediction[0]]:.2f}")

# --- Visualization Section ---
st.header("Data Visualizations")

# Correlation Heatmap
st.subheader("Feature Correlation Heatmap")
# Select a subset of interesting columns for the heatmap
corr_cols = ['studytime', 'failures', 'absences', 'health', 'pass', 'Medu', 'Fedu']
corr_df = load_data() # Reload original data for meaningful correlation
corr_df['pass'] = corr_df['G3'].apply(lambda x: 1 if x >= 10 else 0)


fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_df[corr_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
st.pyplot(fig)

# Pass vs Fail Rates
st.subheader("Pass vs. Fail Rates by Attributes")
col1, col2 = st.columns(2)

def plot_pass_fail(column, ax):
    sns.countplot(x=column, hue='pass', data=corr_df, palette='viridis', ax=ax)
    ax.set_title(f'Pass/Fail Rate by {column.capitalize()}')

fig1, ax1 = plt.subplots()
plot_pass_fail('studytime', ax1)
col1.pyplot(fig1)

fig2, ax2 = plt.subplots()
plot_pass_fail('internet', ax2)
col2.pyplot(fig2)

# --- Optional: File Upload ---
st.sidebar.title("Test with your own data")
uploaded_file = st.sidebar.file_uploader("Upload your input CSV file", type=["csv"])

if uploaded_file is not None:
    input_test_df = pd.read_csv(uploaded_file, sep=';')
    # Preprocess the uploaded data in the same way as the training data
    # (This is a simplified version, a real-world app would need more robust preprocessing)
    st.write("Predictions on uploaded data:")
    st.dataframe(input_test_df)
