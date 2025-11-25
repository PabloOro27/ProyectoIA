# Agente Clasificador Inteligente de Vocales

**Universidad de Occidente - Extension San Pedro Sacatepequez**  
**Carrera:** Ingenieria en Sistemas
**Curso:** Inteligencia Artificial 

## Descripcion del Proyecto

Sistema de clasificacion automatica de las cinco vocales (A, E, I, O, U) a partir de imagenes de escritura a mano utilizando tecnicas de Machine Learning clasico con razonamiento probabilistico.

## Estructura del Proyecto

```
ProyectoFinal/
│
├── datos/                    # Dataset de imagenes
│   ├── A/                   # Imagenes de la vocal A
│   ├── E/                   # Imagenes de la vocal E
│   ├── I/                   # Imagenes de la vocal I
│   ├── O/                   # Imagenes de la vocal O
│   └── U/                   # Imagenes de la vocal U
│
├── cargarDatos.py           # Carga y preprocesamiento de imagenes
├── entrenarModelos.py       # Entrenamiento de clasificadores
├── Main.py                   # Aplicacion grafica para demostracion
└── README.md              
```

## Archivos Generados Automaticamente

- `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy` - Datos procesados
- `modelo_regresion_logistica.pkl`, `modelo_svm.pkl` - Modelos entrenados
- `matrices_confusion.png` - Visualizacion de resultados

## Ejecucion del Proyecto

### 1. Cargar y preparar datos
```bash
python cargarDatos.py
```
- Carga las imagenes desde la carpeta `datos/`
- Convierte imagenes a vectores de caracteristicas 
- Normaliza los pixeles al rango [0,1]
- Divide en 80% entrenamiento y 20% prueba

### 2. Entrenar modelos
```bash
python entrenarModelos.py
```
- Entrena los dos clasificadores seleccionados
- Genera matrices de confusion
- Analiza casos de incertidumbre
- Guarda los modelos entrenados

### 3. Ejecutar demostracion
```bash
python Main.py
```
- Interfaz grafica para probar el sistema
- Permite cargar nuevas imagenes
- Muestra predicciones y probabilidades

## Modelos de Machine Learning Utilizados

### 1. Regresion Logistica
- **Tipo:** Modelo lineal probabilistico
- **Ventajas:** 
  - Proporciona probabilidades directas para cada clase
  - Rapido entrenamiento y prediccion
  - Interpretable y simple
- **Por que se eligio:** Cumple con el requisito de razonamiento probabilistico y es excelente como modelo base
- **Precision obtenida:** 93.75%

### 2. SVM (Support Vector Machine)
- **Tipo:** Modelo no lineal con kernel RBF
- **Ventajas:**
  - Excelente para datos de alta dimension como imagenes
  - Robusto ante overfitting
  - Mejor rendimiento en clasificacion de imagenes
- **Por que se eligio:** Es uno de los mejores algoritmos para clasificacion de imagenes y complementa bien a la regresion logistica
- **Precision obtenida:** 96.25%

## Caracteristicas Implementadas

### Preprocesamiento de Imagenes
- Conversion a escala de grises
- Redimensionamiento a 28x28 pixeles
- Normalizacion de valores [0,1]
- Aplanamiento a vector de 784 caracteristicas

### Validacion y Optimizacion
- Division estratificada 80/20
- Validacion cruzada implementada
- Optimizacion de hiperparametros

### Razonamiento Probabilistico
- Muestra probabilidad de confianza para cada vocal
- Identifica casos inciertos cuando la diferencia entre las dos probabilidades mas altas es menor al 20%
- Ejemplo: Si predice A con 48% y O con 47%, marca el caso como incierto

### Analisis Estadistico
- Matrices de confusion para ambos modelos
- Identificacion de pares de vocales mas confundidos
- Metricas de precision por modelo

## Dataset

- **Total de imagenes:** 396 (aproximadamente 80 por vocal)
- **Composicion:** 50% imagenes sinteticas + 50% escritas a mano
- **Formato:** PNG/JPG en escala de grises
- **Tamaño procesado:** 28x28 pixeles

## Resultados Obtenidos

- **Mejor modelo:** SVM con 96.25% de precision
- **Casos inciertos detectados:** 
  - Regresion Logistica: 7 de 80 casos (8.75%)
  - SVM: 2 de 80 casos (2.5%)
- **Pares mas confundidos:** A-O y E-I

## Conclusiones

1. El SVM demostro ser superior para clasificacion de imagenes de vocales
2. El sistema identifica correctamente cuando no esta seguro de una prediccion
3. La combinacion de imagenes sinteticas y reales mejoro la generalizacion
4. El preprocesamiento fue crucial para el buen rendimiento


## Librerias Principales

- **scikit-learn:** Algoritmos de Machine Learning
- **numpy:** Operaciones numericas
- **PIL/Pillow:** Procesamiento de imagenes
- **matplotlib:** Visualizacion
- **tkinter:** Interfaz grafica (incluido en Python)
