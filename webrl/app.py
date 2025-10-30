from flask import Flask, request, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Ruta del modelo
MODEL_PATH = 'modelo_salario.pkl'

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"El archivo del modelo no se encuentra en la ruta: {MODEL_PATH}")

try:
    modelo = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    modelo = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if modelo is None:
        return render_template('index.html', prediction_text="Error: El modelo no está cargado.")

    try:
        experience = request.form.get('experience', '')
        experience_float = float(experience)
        features = np.array([[experience_float]])
        prediction = modelo.predict(features)[0]
        prediction_formatted = f"${prediction:,.2f}"
        return render_template('index.html',
                               prediction_text=f'El Salario Predicho para {experience_float} años de experiencia es: {prediction_formatted}')
    except ValueError:
        return render_template('index.html', prediction_text='Error: Por favor, ingrese un valor numérico válido.')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Ocurrió un error inesperado: {e}')

if __name__ == "__main__":
    app.run(debug=True)