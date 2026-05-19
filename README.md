# Retos_Unidad_4
# Predicción de Abandono de Clientes (Customer Churn) - Telco Latam 

**Integrantes:** - Carlos Andrés Castro Díaz  - 55222526
                 - Alex David Cuevas Abril - 55222530
                 
**Reto Asignado:** #1 - Predicción de Abandono de Clientes (Churn) Caso de uso: Telco Latam


Una empresa de telecomunicaciones pierde el 27% de sus clientes cada año. El director
comercial quiere intervenir ANTES de que un cliente cancele, ofreciendo descuentos o mejoras
de plan a aquellos que están en riesgo de abandono.

El equipo debe construir un modelo que, dado el perfil de un cliente y su historial de uso,
prediga la probabilidad de que cancele su contrato en los próximos meses.

## Descripción del Proyecto

Este repositorio contiene el pipeline completo de Machine Learning desarrollado para predecir la probabilidad de que un cliente de una empresa de telecomunicaciones cancele su contrato (Churn). El proyecto aborda el ciclo de vida completo de los datos: desde la ingesta y el Análisis Exploratorio de Datos (EDA), hasta el preprocesamiento, modelado predictivo y despliegue para inferencia en vivo.

El modelo subyacente es una **Red Neuronal Artificial (ANN)** construida con TensorFlow/Keras, diseñada para resolver un problema de clasificación binaria optimizando métricas de *Accuracy* y *ROC AUC*.

## Estructura del Repositorio

El proyecto cumple con los entregables requeridos para la evaluación:

* `DataSet1.ipynb`: Notebook principal con el código ejecutado, celdas de texto explicativas y justificación de decisiones técnicas.
* `modelo_churn.keras`: Modelo de Red Neuronal entrenado y serializado.
* `scaler.pkl`: Preprocesador (StandardScaler) serializado, necesario para escalar nuevos datos durante la inferencia.
* `Presentacion_Reto1.pdf`: Slides de soporte para la sustentación del proyecto.
* `README.md`: Documentación e instrucciones del repositorio.

##  Instrucciones para Reproducir el Experimento

Para garantizar la reproducibilidad y evitar problemas de dependencias locales o variables de entorno, se recomienda ejecutar este proyecto utilizando **Google Colab**.

### Paso 1: Configurar el Entorno
1. Abra el archivo `DataSet1.ipynb` en Google Colab.
2. Asegúrese de instalar la dependencia necesaria para la descarga directa del dataset ejecutando en la primera celda:
   pip install kagglehub
   
## Paso 2: Ingesta de Datos Automática
El notebook está configurado para no depender de archivos locales estáticos. La ingesta se realiza conectándose directamente a los servidores de Kaggle mediante la librería kagglehub. El dataset utilizado es el IBM Telco Customer Churn. Simplemente ejecute la celda correspondiente y los datos se cargarán en la memoria (pandas DataFrame).

## Paso 3: Ejecución del Pipeline

Ejecute las celdas de forma secuencial. El notebook incluye:

- EDA: Visualizaciones de distribuciones y correlaciones clave.

- Limpieza: Tratamiento de valores nulos (ej. TotalCharges) y eliminación de columnas no predictivas (customerID).

- Preprocesamiento: One-Hot Encoding, escalado estándar y división de datos (random_state=42).

- Modelado y Evaluación: Entrenamiento de la arquitectura Dense + Dropout y generación de la matriz de confusión y curvas de aprendizaje.

## Paso 4: Inferencia en Vivo
En la sección final del notebook ("Inferencia con datos nuevos"), puede modificar los parámetros del diccionario nuevo_cliente para simular diferentes perfiles comerciales y observar cómo el modelo calcula la probabilidad de abandono en tiempo real.

## Tecnologías Utilizadas
Lenguaje: Python 3.10

Manipulación de Datos: Pandas, NumPy

Visualización: Matplotlib, Seaborn

Machine Learning Clásico: Scikit-Learn (Preprocesamiento y métricas)

Deep Learning: TensorFlow / Keras (Arquitectura ANN)

Despliegue/Almacenamiento: Joblib
