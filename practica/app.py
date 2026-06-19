from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd

app = Flask(__name__)

# Cargar el modelo entrenado al iniciar el servidor
try:
    model = joblib.load('modelo.pkl')
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    model = None

# Mapeos basados en el OrdinalEncoder de tu Jupyter Notebook
MAP_JOB = {'admin.':0, 'blue-collar':1, 'entrepreneur':2, 'housemaid':3, 'management':4, 'retired':5, 'self-employed':6, 'services':7, 'student':8, 'technician':9, 'unemployed':10, 'unknown':11}
MAP_MARITAL = {'divorced':0, 'married':1, 'single':2}
MAP_EDUCATION = {'primary':0, 'secondary':1, 'tertiary':2, 'unknown':3}
MAP_DEFAULT = {'no':0, 'yes':1}
MAP_HOUSING = {'no':0, 'yes':1}
MAP_LOAN = {'no':0, 'yes':1}
MAP_CONTACT = {'cellular':0, 'telephone':1, 'unknown':2}
MAP_MONTH = {'jan':0, 'feb':1, 'mar':2, 'apr':3, 'may':4, 'jun':5, 'jul':6, 'aug':7, 'sep':8, 'oct':9, 'nov':10, 'dec':11}
MAP_POUTCOME = {'failure':0, 'other':1, 'success':2, 'unknown':3}
MAP_DEPOSIT = {'no':0, 'yes':1}

# Diseño de la interfaz gráfica (HTML + CSS)
HTML_FORM = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Predicción de Balance Bancario</title>
    <style>
        body { font-family: 'Segoe UI', Arial, sans-serif; background-color: #f0f4f8; margin: 0; padding: 20px; display: flex; justify-content: center; }
        .container { background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); max-width: 600px; width: 100%; }
        h2 { text-align: center; color: #2c3e50; margin-bottom: 20px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        .form-group { margin-bottom: 10px; }
        label { display: block; margin-bottom: 5px; color: #34495e; font-weight: 600; font-size: 14px; }
        input, select { width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 6px; box-sizing: border-box; }
        button { grid-column: span 2; padding: 12px; background-color: #3498db; border: none; border-radius: 6px; color: white; font-size: 16px; font-weight: bold; cursor: pointer; margin-top: 15px; }
        button:hover { background-color: #2980b9; }
        .result { grid-column: span 2; margin-top: 20px; padding: 15px; border-radius: 6px; text-align: center; font-size: 18px; font-weight: bold; display: none; }
        .success { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
        .error { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    </style>
</head>
<body>
    <div class="container">
        <h2>Formulario de Predicción de Balance</h2>
        <form id="predictForm" class="grid">
            <div class="form-group"><label>Edad (age):</label><input type="number" name="age" value="30" required></div>
            <div class="form-group">
                <label>Trabajo (job):</label>
                <select name="job">
                    <option value="admin.">Admin</option><option value="blue-collar">Blue-collar</option>
                    <option value="entrepreneur">Entrepreneur</option><option value="housemaid">Housemaid</option>
                    <option value="management" selected>Management</option><option value="retired">Retired</option>
                    <option value="self-employed">Self-employed</option><option value="services">Services</option>
                    <option value="student">Student</option><option value="technician">Technician</option>
                    <option value="unemployed">Unemployed</option><option value="unknown">Unknown</option>
                </select>
            </div>
            <div class="form-group">
                <label>Estado Civil (marital):</label>
                <select name="marital">
                    <option value="married" selected>Casado (married)</option>
                    <option value="single">Soltero (single)</option>
                    <option value="divorced">Divorciado (divorced)</option>
                </select>
            </div>
            <div class="form-group">
                <label>Educación (education):</label>
                <select name="education">
                    <option value="primary">Primaria</option><option value="secondary" selected>Secundaria</option>
                    <option value="tertiary">Terciaria</option><option value="unknown">Desconocido</option>
                </select>
            </div>
            <div class="form-group"><label>¿Incumplió pago? (default):</label><select name="default"><option value="no" selected>No</option><option value="yes">Sí</option></select></div>
            <div class="form-group"><label>¿Préstamo vivienda? (housing):</label><select name="housing"><option value="no">No</option><option value="yes" selected>Sí</option></select></div>
            <div class="form-group"><label>¿Préstamo personal? (loan):</label><select name="loan"><option value="no" selected>No</option><option value="yes">Sí</option></select></div>
            <div class="form-group"><label>Contacto (contact):</label><select name="contact"><option value="cellular" selected>Celular</option><option value="telephone">Teléfono</option><option value="unknown">Desconocido</option></select></div>
            <div class="form-group"><label>Día (day):</label><input type="number" name="day" value="15" required></div>
            <div class="form-group">
                <label>Mes (month):</label>
                <select name="month">
                    <option value="jan">Enero</option><option value="feb">Febrero</option><option value="mar">Marzo</option>
                    <option value="apr">Abril</option><option value="may" selected>Mayo</option><option value="jun">Junio</option>
                    <option value="jul">Julio</option><option value="aug">Agosto</option><option value="sep">Septiembre</option>
                    <option value="oct">Octubre</option><option value="nov">Noviembre</option><option value="dec">Diciembre</option>
                </select>
            </div>
            <div class="form-group"><label>Duración (duration):</label><input type="number" name="duration" value="200" required></div>
            <div class="form-group"><label>Campaña (campaign):</label><input type="number" name="campaign" value="1" required></div>
            <div class="form-group"><label>Días transcurridos (pdays):</label><input type="number" name="pdays" value="-1" required></div>
            <div class="form-group"><label>Contactos previos (previous):</label><input type="number" name="previous" value="0" required></div>
            <div class="form-group"><label>Resultado previo (poutcome):</label><select name="poutcome"><option value="unknown" selected>Desconocido</option><option value="failure">Fallo</option><option value="other">Otro</option><option value="success">Éxito</option></select></div>
            <div class="form-group"><label>¿Depósito realizado? (deposit):</label><select name="deposit"><option value="no" selected>No</option><option value="yes">Sí</option></select></div>
            <button type="submit">Realizar Predicción</button>
        </form>
        <div id="resultBox" class="result"></div>
    </div>

    <script>
        document.getElementById('predictForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const data = Object.fromEntries(formData.entries());
            const resultBox = document.getElementById('resultBox');
            resultBox.style.display = 'none';

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                const result = await response.json();
                if (response.ok) {
                    resultBox.className = 'result success';
                    resultBox.innerText = `Balance Predicho: $${result.prediccion_balance.toFixed(2)}`;
                } else {
                    resultBox.className = 'result error';
                    resultBox.innerText = `Error: ${result.error}`;
                }
            } catch (err) {
                resultBox.className = 'result error';
                resultBox.innerText = 'Error al comunicar con el servidor.';
            }
            resultBox.style.display = 'block';
        });
    </script>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HTML_FORM)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Modelo no cargado en el servidor."}), 500

    try:
        data = request.get_json()
        
        # Mapear las 16 características en el orden EXACTO que pide tu regresión lineal
        input_dict = {
            'age': [float(data['age'])],
            'job': [MAP_JOB[data['job']]],
            'marital': [MAP_MARITAL[data['marital']]],
            'education': [MAP_EDUCATION[data['education']]],
            'default': [MAP_DEFAULT[data['default']]],
            'housing': [MAP_HOUSING[data['housing']]],
            'loan': [MAP_LOAN[data['loan']]],
            'contact': [MAP_CONTACT[data['contact']]],
            'day': [float(data['day'])],
            'month': [MAP_MONTH[data['month']]],
            'duration': [float(data['duration'])],
            'campaign': [float(data['campaign'])],
            'pdays': [float(data['pdays'])],
            'previous': [float(data['previous'])],
            'poutcome': [MAP_POUTCOME[data['poutcome']]],
            'deposit': [MAP_DEPOSIT[data['deposit']]]
        }
        
        # Crear el DataFrame conservando los nombres de las columnas
        df_input = pd.DataFrame(input_dict)
        
        # Ejecutar la predicción
        prediction = model.predict(df_input)
        
        return jsonify({
            "prediccion_balance": float(prediction[0])
        })

    except KeyError as e:
        return jsonify({"error": f"Falta el campo o mapeo de: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
