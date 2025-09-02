import pandas as pd 
import numpy as np 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocessing import preprocessing

data = pd.read_csv('loan_data.csv')

std_scalled_X_train,y_train,std_scalled_X_test,y_test, std_scaller,ohe_dict,ordinal_maps,target_maps,ranges_mapping = preprocessing(data)


#modeling
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb.fit(std_scalled_X_train,y_train)
y_predicted = xgb.predict(std_scalled_X_test)
score_acc = accuracy_score(y_test , y_predicted)
score_precision = precision_score(y_test , y_predicted)
score_recall = recall_score(y_test , y_predicted)
score_f1 = f1_score(y_test , y_predicted)

print(f"Model: {xgb.__class__.__name__}")
print(f"Accuracy  : {score_acc:.4f}")
print(f"Precision : {score_precision:.4f}")
print(f"Recall    : {score_recall:.4f}")
print(f"F1 Score  : {score_f1:.4f}")



import pickle

# Save StandardScaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(std_scaller, f)

# Save OneHotEncoders
with open("one_hot_encoders.pkl", "wb") as f:
    pickle.dump(ohe_dict, f)

# Save ordinal mappings
with open("ordinal_maps.pkl", "wb") as f:
    pickle.dump(ordinal_maps, f)

# Save target encodings
with open("target_encoders.pkl", "wb") as f:
    pickle.dump(target_maps, f)

# Save ranges mapping
with open("ranges_mapping.pkl", "wb") as f:
    pickle.dump(ranges_mapping, f)

with open("xgb_model.pkl", "wb") as f:
    pickle.dump(xgb, f)
