import pandas as pd
import pickle

# This is the Way to Load ML components.
s = pickle.load(open(__file__.replace('predict_ml.py', 'scalar.pkl'), 'rb'))
m = pickle.load(open(__file__.replace('predict_ml.py', 'rf_model.pkl'), 'rb'))
c = pickle.load(open(__file__.replace('predict_ml.py', 'columns.pkl'), 'rb'))

#function for ml prediction !
# A dictionary from the frontend or user input(data_dict)
def predict_ml(data_dict):
    df = pd.DataFrame([data_dict])[c] #Converts the dictionary to a DataFrame
    transformed = s.transform(df)
    pred = m.predict(transformed)
    return int(pred[0])
