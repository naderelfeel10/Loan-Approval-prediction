import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

def divide_into_ranges(bins,labels,cols,train,test):
    ranges_dict = {}
    # Apply binning
    for b,l,col in zip(bins,labels,cols):
        train[f"{col}_group"] = pd.cut(train[col], bins=b, labels=l, right=True)
        test[f"{col}_group"] = pd.cut(test[col], bins=b, labels=l, right=True)
        mapping = {label: idx for idx, label in enumerate(l)}
        # Apply mapping
        train[f"{col}_mapped"] = train[f"{col}_group"].map(mapping)
        test[f"{col}_mapped"] = test[f"{col}_group"].map(mapping)
                # Save both mapping and bins in one dic
        ranges_dict[col] = {
            "mapping": mapping,
            "bins": b,
            "labels": l
        }

    return ranges_dict
    



def feature_eng(train,test):
    train['person_exp_range'] = (train['person_emp_exp'] // 5)
    test['person_exp_range'] = (test['person_emp_exp'] // 5)


def one_hot_encoding(ohe_cols,train,test):
    ohe_dict = {}
    for col in ohe_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        one_hot_train = ohe.fit_transform(train[[col]])
        one_hot_test = ohe.transform(test[[col]])

        one_hot_train_df = pd.DataFrame(
            one_hot_train,
            columns = ohe.get_feature_names_out([col]),
            index=train.index
            )
        one_hot_test_df = pd.DataFrame(
            one_hot_test,
            columns = ohe.get_feature_names_out([col]),
            index=test.index
        )
        train = pd.concat([train,one_hot_train_df],axis=1)
        test = pd.concat([test,one_hot_test_df],axis=1)
        ohe_dict[col] = ohe
    return train,test,ohe_dict    
        


#ordinal encoding 
def ordinal_encoding(train_df, test_df, maps, cols):
    ordinal_maps = {}
    for idx, mapping in enumerate(maps):
        col = cols[idx]
        train_df[f"{col}_ordinal"] = train_df[col].map(mapping)
        test_df[f"{col}_ordinal"] = test_df[col].map(mapping)
        ordinal_maps[col] = mapping  
    return train_df, test_df, ordinal_maps

def target_encoding(cols,train,test):
    target_maps = {}
    for i in cols:
        map = train.groupby(i)['loan_status'].mean()
        train[i+'_tar_enc'] = train[i].map(map)
        test[i+'_tar_enc'] = test[i].map(map)
        target_maps[i] = map
    return target_maps    


def preprocessing(data):
    data.dropna(inplace=True)
    data.drop_duplicates(inplace=True)
    train, test = train_test_split(data, test_size=0.25, random_state=42)

    #divide age into cats
    age_bins = [18, 24, 34, 44, 54, 64, 100]  
    age_labels = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    cred_bins = [0, 5, 10, 15, 20, 30]
    cred_labels = ['0-5 yrs', '6-10 yrs', '11-15 yrs', '16-20 yrs', '21-30 yrs']
    bins = [age_bins,cred_bins]
    labels = [age_labels,cred_labels]
    cols = ['person_age','cb_person_cred_hist_length']
    ranges_mapping = divide_into_ranges(bins,labels,cols,train,test)


    feature_eng(train,test)


    ohe_cols = ['person_gender','person_home_ownership','loan_intent']
    train,test,ohe_dict = one_hot_encoding(ohe_cols,train,test)


    #ordinal encoding 
    ordinal_maps,cols = [],[]
    education_mapping = {'High School': 0,'Associate': 1,'Bachelor': 2,'Master': 3,'Doctorate': 4}
    previous_loan_mapping = {'Yes' : 1 , 'No' : 0}
    ordinal_maps = [education_mapping, previous_loan_mapping]
    cols = ['person_education', 'previous_loan_defaults_on_file']
    train, test,maps = ordinal_encoding(train,test,ordinal_maps,cols)


    target_encoding_cols = ['person_education','person_home_ownership','loan_intent']
    target_maps  = target_encoding(target_encoding_cols,train,test)

    numeric_train = train.select_dtypes('number').reset_index(drop=True)
    numeric_test = test.select_dtypes('number').reset_index(drop=True)

    X_train = numeric_train.drop(columns=['loan_status'])
    y_train = numeric_train[['loan_status']]
    X_test = numeric_test.drop(columns=['loan_status'])
    y_test = numeric_test[['loan_status']]
    #scalling
    std_scaller = StandardScaler()
    std_scalled_X_train = std_scaller.fit_transform(X_train)
    std_scalled_X_test = std_scaller.transform(X_test)

    return std_scalled_X_train,y_train,std_scalled_X_test,y_test, std_scaller,ohe_dict,maps,target_maps,ranges_mapping
















