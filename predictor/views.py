import os
import pickle
from django.shortcuts import render

def index(request):
    prediction = None
    error = None
    
    if request.method == 'POST':
        try:
            # 1. Get user input from the form
            units_consumed = float(request.POST.get('units_consumed'))
            
            # 2. Get the path to the trained pickle model
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, 'bill_model.pkl')
            
            # 3. Load the model from the pickle file
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
                
            poly = model_data['poly']
            model = model_data['model']
            
            # 4. Transform the input using PolynomialFeatures
            # Model expects a 2D array, so we wrap units_consumed in [[ ]]
            input_poly = poly.transform([[units_consumed]])
            
            # 5. Predict the bill
            predicted_bill = model.predict(input_poly)[0]
            
            # Format the prediction for template display
            prediction = round(predicted_bill, 2)
            
        except ValueError:
            error = "Please enter a valid number for units."
        except FileNotFoundError:
            error = "Model file not found. Please train the model first."
        except Exception as e:
            error = f"An error occurred: {str(e)}"

    # Pass prediction/error result to template
    return render(request, 'index.html', {'prediction': prediction, 'error': error})
