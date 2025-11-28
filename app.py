from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import os

# --- CONFIGURACIÓN DE RUTAS ---
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))
app = Flask(__name__, template_folder=template_dir)

# --- LISTA EXACTA DE 16 FEATURES ---
FEATURES_ESPERADAS = [
    'TeamStartingEquipmentValue', 'Diff_Equipo_Value', 'Es_Eco_Buy', 'Team_Terrorist', 
    'RLethalGrenadesThrown', 'RNonLethalGrenadesThrown', 
    'Arma_PrimaryAssaultRifle', 'Arma_PrimarySniperRifle', 'Arma_PrimaryHeavy', 
    'Arma_PrimarySMG', 'Arma_PrimaryPistol', 'Arma_Recogida/Otro', 
    'Map_de_dust2', 'Map_de_inferno', 'Map_de_mirage', 'Map_de_nuke'
]

# --- CARGA DE CEREBROS ---
print("Cargando sistema de IA...")
try:
    # 1. Regresión (Kills)
    mdl_kills = joblib.load('modelo_kills.pkl')
    sc_kills = joblib.load('scaler_kills.pkl')
    
    # 2. Regresión (Economía)
    mdl_eco = joblib.load('modelo_economia.pkl')
    sc_eco = joblib.load('scaler_economia.pkl')
    
    # 3. Clasificación (Victoria - SVM)
    mdl_win = joblib.load('modelo_victoria.pkl')
    sc_win = joblib.load('scaler_victoria.pkl')
    pca_win = joblib.load('pca_victoria.pkl')   # <--- ¡IMPORTANTE! EL PCA
    
    print("Modelos, Scalers y PCA cargados.")
except Exception as e:
    print(f"Error cargando archivos: {e}")

# --- FUNCIÓN AUXILIAR ---
def preparar_datos(dict_datos, scaler):
    input_df = pd.DataFrame(columns=FEATURES_ESPERADAS)
    input_df.loc[0] = 0
    for col, val in dict_datos.items():
        if col in input_df.columns:
            input_df.at[0, col] = val
    return scaler.transform(input_df)

# --- RUTAS WEB ---
@app.route('/', methods=['GET'])
def inicio():
    return render_template('index.html')

@app.route('/predecir', methods=['POST'])
def predecir():
    try:
        # 1. Recolectar datos del HTML (Formulario)
        datos = {
            'TeamStartingEquipmentValue': float(request.form.get('equipment_value', 0)),
            'Diff_Equipo_Value': float(request.form.get('diff_value', 0)),
            'Es_Eco_Buy': int(request.form.get('eco_buy', 0)),
            'Team_Terrorist': int(request.form.get('team_side', 0)),
            'RLethalGrenadesThrown': int(request.form.get('lethal_grenades', 0)),
            'RNonLethalGrenadesThrown': int(request.form.get('non_lethal_grenades', 0)),
            # Armas (Inputs numéricos del HTML)
            'Arma_PrimaryAssaultRifle': int(request.form.get('qty_rifles', 0)),
            'Arma_PrimarySniperRifle': int(request.form.get('qty_snipers', 0)),
            'Arma_PrimarySMG': int(request.form.get('qty_smg', 0)),
            'Arma_PrimaryPistol': int(request.form.get('qty_pistols', 0)),
            'Arma_PrimaryHeavy': 0,
            'Arma_Recogida/Otro': 0
        }
        
        # Mapa
        mapa = request.form.get('map_name')
        if mapa in FEATURES_ESPERADAS:
            datos[mapa] = 1

        # Generar DataFrame base escalado para regresiones
        # Nota: Kills y Eco usan sus propios scalers, pero no PCA.
        
        # --- PREDICCIÓN 1: KILLS ---
        X_k = preparar_datos(datos, sc_kills)
        p_kills = mdl_kills.predict(X_k)[0]
        
        # --- PREDICCIÓN 2: ECONOMÍA ---
        X_e = preparar_datos(datos, sc_eco)
        p_eco = mdl_eco.predict(X_e)[0]
        
        # --- PREDICCIÓN 3: VICTORIA (CON PCA) ---
        # 1. Preparar DF
        input_df = pd.DataFrame(columns=FEATURES_ESPERADAS)
        input_df.loc[0] = 0
        for col, val in datos.items():
            if col in input_df.columns:
                input_df.at[0, col] = val
        
        # 2. Escalar con el scaler de Victoria
        X_w_sc = sc_win.transform(input_df)
        
        # 3. Transformar con PCA (¡Paso Clave!)
        X_w_pca = pca_win.transform(X_w_sc)
        
        # 4. Predecir con SVM
        prob_win_val = mdl_win.predict_proba(X_w_pca)[0][1]
        
        # --- RESULTADO PARA EL TEMPLATE ---
        resultado = {
            "kills": f"{p_kills:.1f}",
            "supervivientes": f"{p_eco:.1f}",
            "prob_victoria_txt": f"{prob_win_val*100:.1f}%",
            "prob_victoria_val": round(prob_win_val*100)
        }
        
        return render_template('resultados.html', res=resultado)

    except Exception as e:
        return f"<h2 style='color:red'>Error en el servidor: {str(e)}</h2><br><p>Verifica que los 7 archivos .pkl estén en la carpeta.</p>"

if __name__ == '__main__':
    app.run(debug=True, port=5000)