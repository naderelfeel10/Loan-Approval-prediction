import streamlit as st
import pandas as pd
import pickle
import joblib

with open("scaler.pkl", "rb") as f:
    std_scaler = pickle.load(f)

with open("one_hot_encoders.pkl", "rb") as f:
    ohe_dict = pickle.load(f)

with open("ordinal_maps.pkl", "rb") as f:
    ordinal_maps = pickle.load(f)

with open("target_encoders.pkl", "rb") as f:
    target_maps = pickle.load(f)

with open("ranges_mapping.pkl", "rb") as f:
    ranges_mapping = pickle.load(f)

# Load trained model
with open("xgb_model.pkl", "rb") as f:
    model = pickle.load(f)


def preprocess_input(df):
    # Apply ranges mapping
    for col, info in ranges_mapping.items():
        mapping = info['mapping']
        bins = info['bins']
        labels = info['labels']
        df[f"{col}_group"] = pd.cut(df[col], bins=bins, labels=labels, right=True)
        df[f"{col}_mapped"] = df[f"{col}_group"].map(mapping)


    df['person_exp_range'] = df['person_emp_exp'] // 5

    for col, ohe in ohe_dict.items():
        ohe_df = pd.DataFrame(ohe.transform(df[[col]]),
                              columns=ohe.get_feature_names_out([col]),
                              index=df.index)
        df = pd.concat([df, ohe_df], axis=1)

    # Ordinal encoding
    for col,map in ordinal_maps.items():
        df[col+'_ordinal'] = df[col].map(map)

    for i,map in target_maps.items():
        df[i+'_tar_enc'] = df[i].map(map)

    numeric_df = df.select_dtypes('number').reset_index(drop=True)

    numeric_scaled = std_scaler.transform(numeric_df)

    return numeric_scaled


# ------------------ Streamlit App ------------------
st.title("Loan Default Prediction App")

# User inputs
person_age = st.number_input("Person Age", min_value=18, max_value=100, value=25)
person_gender = st.selectbox("Person Gender", ["male", "female"])
person_education = st.selectbox("Person Education", ["High School","Associate","Bachelor","Master","Doctorate"])
person_income = st.number_input("Person Income", min_value=0, value=10000)
person_emp_exp = st.number_input("Person Employment Experience (years)", min_value=0, value=0)
person_home_ownership = st.selectbox("Home Ownership", ["OWN","RENT","MORTGAGE"])
loan_amnt = st.number_input("Loan Amount", min_value=0, value=1000)
loan_intent = st.selectbox("Loan Intent", ["EDUCATION","DEBTCONSOLIDATION","PERSONAL","VENTURE","HOMEIMPROVEMENT"])
loan_int_rate = st.number_input("Loan Interest Rate", min_value=0.0, value=10.0)
loan_percent_income = st.number_input("Loan Percent Income", min_value=0.0, value=0.1)
cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, value=2)
credit_score = st.number_input("Credit Score", min_value=0, max_value=850, value=600)
previous_loan_defaults_on_file = st.selectbox("Previous Loan Defaults", ["Yes","No"])

# Collect inputs into a DataFrame
input_df = pd.DataFrame([{
    "person_age": person_age,
    "person_gender": person_gender,
    "person_education": person_education,
    "person_income": person_income,
    "person_emp_exp": person_emp_exp,
    "person_home_ownership": person_home_ownership,
    "loan_amnt": loan_amnt,
    "loan_intent": loan_intent,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_cred_hist_length": cb_person_cred_hist_length,
    "credit_score": credit_score,
    "previous_loan_defaults_on_file": previous_loan_defaults_on_file
}])

# Prediction button
if st.button("Predict Loan Default"):
    X_new = preprocess_input(input_df)
    pred = model.predict(X_new)
    #prob = model.predict_proba(X_new)[:,1]

    if pred[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Not Approved")