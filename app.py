import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# 1. Configuración de la página
st.set_page_config(page_title="Telco Latam - Churn Predictor", page_icon="📞", layout="centered")

# 2. Cargar modelo y preprocesador (Se usa st.cache_resource para no recargarlos en cada clic)
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('modelo_churn.keras')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# 3. Diseño de la Interfaz
st.title("📞 Predictor de Abandono (Churn)")
st.markdown("### Simulador de Riesgo de Clientes - Telco Latam")
st.write("Ingrese los datos del cliente para evaluar la probabilidad de que cancele su servicio.")

# 4. Formulario de entrada de datos
st.sidebar.header("Perfil del Cliente")

# Creamos las variables usando widgets interactivos
tenure = st.sidebar.slider("Antigüedad (Meses)", min_value=0, max_value=72, value=2)
monthly_charges = st.sidebar.number_input("Cargos Mensuales ($)", min_value=15.0, max_value=120.0, value=95.0)
total_charges = st.sidebar.number_input("Cargos Totales ($)", min_value=15.0, max_value=9000.0, value=190.0)

# Selectores para variables categóricas (One-Hot Encoding manual simulado)
contract_type = st.sidebar.selectbox("Tipo de Contrato", ["Mes a mes", "Un año", "Dos años"])
internet_service = st.sidebar.selectbox("Servicio de Internet", ["DSL", "Fibra Óptica", "No"])

# 5. Botón de Predicción
if st.button("Evaluar Riesgo Comercial", type="primary"):
    
    # 6. Preparar los datos (Mapeo EXACTO a la estructura de 30 columnas del dataset Telco)
    input_data = np.zeros(30) 
    
    # Asignamos valores numéricos a sus índices correctos
    input_data[1] = tenure           # Columna 1: tenure
    input_data[2] = monthly_charges  # Columna 2: MonthlyCharges
    input_data[3] = total_charges    # Columna 3: TotalCharges
    
    # Lógica de One-Hot Encoding para el Tipo de Contrato
    if contract_type == "Un año":
        input_data[24] = 1 # Columna 24: Contract_One year
    elif contract_type == "Dos años":
        input_data[25] = 1 # Columna 25: Contract_Two year
        
    # Lógica de One-Hot Encoding para el Servicio de Internet
    if internet_service == "Fibra Óptica":
        input_data[10] = 1 # Columna 10: InternetService_Fiber optic
    elif internet_service == "No":
        input_data[11] = 1 # Columna 11: InternetService_No
        
    # Convertir a array 2D para que el modelo lo acepte
    input_array = input_data.reshape(1, -1)
    
    # Aquí iría un try-except en producción para manejar errores de dimensiones con el scaler
    try:
        input_scaled = scaler.transform(input_array)
        probabilidad = model.predict(input_scaled)[0][0]
        
        # 7. Mostrar Resultados
        st.markdown("---")
        st.subheader("Resultado del Análisis:")
        
        prob_porcentaje = probabilidad * 100
        
        # Lógica visual
        if probabilidad > 0.5:
            st.error(f"🚨 ALTO RIESGO: Probabilidad de abandono del {prob_porcentaje:.2f}%")
            st.write("**Acción sugerida:** Contactar inmediatamente al cliente para ofrecer plan de retención.")
        else:
            st.success(f"✅ CLIENTE SEGURO: Probabilidad de abandono del {prob_porcentaje:.2f}%")
            st.write("**Acción sugerida:** Mantener monitoreo estándar.")
            
    except ValueError as e:
         st.error(f"Error de dimensiones de datos. Asegúrate de que el input tenga exactamente las columnas requeridas por tu modelo. Detalle: {e}")

st.caption("Desarrollado para la clase de Inteligencia Artificial Moderna - Universidad de Boyacá.")