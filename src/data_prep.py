#!/usr/bin/env python
# coding: utf-8

# In[4]:


import re
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# In[5]:


MONTH_MAP = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
             "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


# In[6]:


def basic_cleaning(df2, drop_duration=True):
    """
    Cleaning rules that do NOT learn anything from the data.
    Applied to both df2 and Train inside dataprep, so every statistic
    taken from Train (mode, IQR, ...) is computed on the same cleaned columns.
    """
    df = df2.copy()

    # Standardize column names and text values
    df.columns = df.columns.str.strip().str.lower()
    for col in df.select_dtypes(exclude='number').columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # 'unknown' in job / education = real missing value -> NaN
    # ('unknown' in contact / poutcome is kept: it is a meaningful category)
    for col in ["job", "education"]:
        if col in df.columns:
            df[col] = df[col].replace("unknown", np.nan)

    # Binary yes/no -> 1/0
    for col in ["default", "housing", "loan"]:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0})

    # Month name -> number
    if "month" in df.columns:
        df["month"] = df["month"].map(MONTH_MAP)

    # pdays = -1 means "never contacted before"
    if "pdays" in df.columns:
        df["was_contacted_before"] = (df["pdays"] != -1).astype(int)
        df["pdays"] = df["pdays"].replace(-1, 0)

    # 'duration' is known only AFTER the call -> data leakage
    if drop_duration and "duration" in df.columns:
        df = df.drop(columns="duration")

    return df


# In[8]:


def dataprep(df2, Train, scaling_data=True, Handling_Outliers=True,
             Handling_Missing_Values_Not_DT=True, Handling_Missing_Values_DT=False,
             encoding=True, is_training_data=True, drop_duration=True):

    # prevents unexpected side effects
    df = df2.copy()

    ##############################################################
    # 1. Duplicates
    ##############################################################
    if is_training_data:
        df = df.drop_duplicates()   # only drop duplicates in training data

    ##############################################################
    # 2. Basic Cleaning (same rules for df and Train)
    ##############################################################
    df = basic_cleaning(df, drop_duration)
    Train = basic_cleaning(Train, drop_duration)

    ##############################################################
    # 3. Drop rows missing ALL values
    ##############################################################
    df.dropna(how='all', inplace=True)

    ##############################################################
    # 4. Missing Value Imputation
    ##############################################################
    # Missing indicators are decided from Train, so train and test
    # always end up with the same columns
    cols_with_nan = [c for c in Train.columns if Train[c].isna().any()]

    if Handling_Missing_Values_Not_DT:
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        cat_cols = df.select_dtypes(exclude='number').columns.tolist()

        for col in cols_with_nan:
            df[col + "_missing"] = df[col].isna().astype(int)

        # Categorical: fill with mode from Train
        for col in cat_cols:
            df[col] = df[col].fillna(Train[col].mode()[0])

        # Numeric: MICE - fit on Train only to avoid leakage
        if is_training_data:
            mice = IterativeImputer(max_iter=10, random_state=42)
            mice.fit(Train[numeric_cols])
            joblib.dump(mice, 'mice_imputer.pkl')
        else:
            mice = joblib.load('mice_imputer.pkl')
        df[numeric_cols] = mice.transform(df[numeric_cols])

    if Handling_Missing_Values_DT:
        for col in cols_with_nan:
            df[col + "_missing"] = df[col].isna().astype(int)
        for col in df.select_dtypes(include='number').columns:
            df[col] = df[col].fillna(9999999)
        for col in df.select_dtypes(exclude='number').columns:
            df[col] = df[col].fillna("unknown")    
    ##############################################################
    # 5. Outlier Handling (numeric columns only)
    ##############################################################
    if Handling_Outliers:
        # Bounds always come from Train. Columns with IQR = 0 (pdays, previous)
        # and binary columns are skipped - otherwise every non-typical value
        # would be clipped away.
        cols_to_check = [
            c for c in df.select_dtypes(include='number').columns
            if not c.endswith('_missing') and c in Train.columns
            and Train[c].nunique() > 2          # skip binary columns
        ]
        for col in cols_to_check:
            Q1 = Train[col].quantile(0.25)
            Q3 = Train[col].quantile(0.75)
            IQR = Q3 - Q1
            LOF = Q1 - 3 * IQR  # Lower Outer Fence
            UOF = Q3 + 3 * IQR  # Upper Outer Fence
            # skip if IQR = 0 (pdays, previous) or Train has no outliers here
            if IQR == 0 or not ((Train[col] < LOF) | (Train[col] > UOF)).any():
                continue
            df[col + "_flag"] = ((df[col] < LOF) | (df[col] > UOF)).astype(int)
            df[col] = df[col].clip(lower=LOF, upper=UOF)

    ##############################################################
    # 6. Feature Engineering & Log Transforms
    ##############################################################
    # Signed log for balance (it can be negative)
    df["balance"] = np.sign(df["balance"]) * np.log1p(np.abs(df["balance"]))

    # Right-skewed count columns
    for col in ["campaign", "previous", "pdays"]:
        df[col] = np.log1p(df[col])
    ##############################################################
    # 7. Scaling (numeric columns only)
    ##############################################################
    if scaling_data:
        # Binary / indicator columns are not scaled
        numeric_cols = [
            c for c in df.select_dtypes(include='number').columns
            if not c.endswith('_missing') and not c.endswith('_flag')
            and df[c].nunique() > 2
        ]
        if is_training_data:
            scaler = RobustScaler()  # Median & IQR - not sensitive to outliers
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            joblib.dump((scaler, numeric_cols), 'scaler.pkl')
        else:
            scaler, numeric_cols = joblib.load('scaler.pkl')
            df[numeric_cols] = scaler.transform(df[numeric_cols])


    ##############################################################
    # 8. Encoding (categorical columns only)
    ##############################################################
    if encoding:
        cat_cols = df.select_dtypes(exclude='number').columns.tolist()
        num_cols = df.select_dtypes(include='number').columns.tolist()

        if is_training_data:
            ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            ohe_array = ohe.fit_transform(df[cat_cols])
            joblib.dump(ohe, 'ohe.pkl')
        else:
            ohe = joblib.load('ohe.pkl')
            ohe_array = ohe.transform(df[cat_cols])

        ohe_names = ohe.get_feature_names_out(cat_cols)
        df_cat = pd.DataFrame(ohe_array, columns=ohe_names, index=df.index)
        df = pd.concat([df[num_cols], df_cat], axis=1)

    ##############################################################
    # 9. Column Name Cleanup
    ##############################################################
    df.columns = (
        df.columns.astype(str)
        .str.replace(r"[<]", "lt", regex=True)
        .str.replace(r"[>]", "gt", regex=True)
        .str.replace(r"[+]", "plus", regex=True)
        .str.replace(".", "", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(" ", "_")
    )
    df.columns = [re.sub(r'.*?__', '', c) for c in df.columns]

    return df


# In[ ]:





# In[ ]:




