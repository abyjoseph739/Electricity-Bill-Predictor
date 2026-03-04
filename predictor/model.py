import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import pickle
import os

def train_and_save_model():
    # Get the directory of the current file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to the dataset
    csv_path = os.path.join(current_dir, 'electricity_bill_extended_dataset.csv')
    
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Input feature (units consumed) and Target variable (bill amount)
    X = df[['units']].values
    y = df['bill'].values
    
    # Transform features for polynomial regression (degree=3)
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)
    
    # Train the Polynomial Regression model
    model = LinearRegression()
    model.fit(X_poly, y)
    
    # Combine the polynomial feature transformer and the model into a dictionary
    model_data = {
        'poly': poly,
        'model': model
    }
    
    # Save the custom pipeline to a pickle file
    pkl_path = os.path.join(current_dir, 'bill_model.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(model_data, f)
        
    print(f"Model successfully trained and saved to {pkl_path}")

if __name__ == '__main__':
    train_and_save_model()
