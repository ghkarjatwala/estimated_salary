import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("Churn_Modelling.csv")

# Drop unnecessary columns
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

# Features and target (Target is EstimatedSalary)
X = df.drop('EstimatedSalary', axis=1)
y = df['EstimatedSalary']

# OneHotEncode categorical variables (with sparse_output=False for sklearn >=1.2)
onehot_encoder_geo = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
geo_encoded = onehot_encoder_geo.fit_transform(X[['Geography']])
geo_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

onehot_encoder_gender = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
gender_encoded = onehot_encoder_gender.fit_transform(X[['Gender']])
gender_df = pd.DataFrame(gender_encoded, columns=onehot_encoder_gender.get_feature_names_out(['Gender']))

# Merge encoded features and drop originals
X = pd.concat([X.drop(['Geography', 'Gender'], axis=1), geo_df, gender_df], axis=1)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train regression model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Streamlit App
st.title("Customer Estimated Salary Prediction App")

# User inputs
credit_score = st.number_input('Credit Score', min_value=300, max_value=900, value=650)
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender', onehot_encoder_gender.categories_[0])
age = st.slider('Age', 18, 92, 30)
tenure = st.slider('Tenure (Years with Bank)', 0, 10, 5)
balance = st.number_input('Account Balance', min_value=0.0, value=50000.0)
num_products = st.slider('Number of Products', 1, 4, 1)
has_cr_card = st.selectbox('Has Credit Card?', [0, 1])
is_active_member = st.selectbox('Is Active Member?', [0, 1])
exited = st.selectbox('Exited (Churn)', [0, 1])  # Keep as feature since it exists in dataset

# Encode inputs
geo_encoded = onehot_encoder_geo.transform([[geography]])
gender_encoded = onehot_encoder_gender.transform([[gender]])

# Create input feature array
user_input = np.array([[credit_score, age, tenure, balance, num_products,
                        has_cr_card, is_active_member, exited]])

user_input = np.concatenate([user_input, geo_encoded, gender_encoded], axis=1)

# Scale input
user_input_scaled = scaler.transform(user_input)

# Prediction
predicted_salary = model.predict(user_input_scaled)[0]

# Display result
st.subheader("Predicted Estimated Salary:")
st.success(f"💰 The predicted estimated salary is: {predicted_salary:,.2f}")





