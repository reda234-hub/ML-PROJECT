'''
 Shared evaluation protocol by abdelahdi :) 
 the fucntion load_data is temp
 im waiting for reda titoz hhh to finish his data preprocessing to use it 

 so u may be wondering how do we use this file!
 for each model u want to evaluate u need to import this file and the call the fucntions in it .
 like this "from evaluation import load_data, get_split, get_cv"

 this functions make sure that all the models are evaluated on the same data and the same splits so the comoparion
 is fair and accurate.

'''
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

RANDOM_STATE = 42   
TEST_SIZE = 0.2    
N_FOLDS = 5        


def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns="customerID")         
    y = (df.pop("Churn") == "Yes").astype(int)  
    return df, y


def get_split(X, y):
    """Stratified 80/20 train/test split: both parts keep 26.5% churn."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,random_state=RANDOM_STATE)


def get_cv():
    """Stratified 5-fold CV object, to pass to cross_val_score / GridSearchCV."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


if __name__ == "__main__":
    import sys
    X, y = load_data(sys.argv[1])
    print(f"Dataset: {X.shape[0]} customers, {X.shape[1]} features, churn rate {y.mean():.1%}")
    X_train, X_test, y_train, y_test = get_split(X, y)
    print(f"Train: {len(X_train)} customers, churn {y_train.mean():.1%}")
    print(f"Test:  {len(X_test)} customers, churn {y_test.mean():.1%}")
    for i, (tr, va) in enumerate(get_cv().split(X_train, y_train), 1):
        print(f"Fold {i}: train {len(tr)}, validation {len(va)}, churn in validation {y_train.iloc[va].mean():.1%}")
