# Agente Clasificador Inteligente de Vocales

Proyecto para el curso de Inteligencia Artificial - Universidad de Occidente
Docente: Esmailer Gómez

## Descripción
Sistema de clasificación de las cinco vocales (A, E, I, O, U) a partir de imágenes de escritura a mano utilizando técnicas de Machine Learning clásico con razonamiento probabilístico.

## Estructura del Proyecto

```
vocal-classifier-project/
│
├── datos/                      # Dataset de imágenes                    
│   ├── A/
│   ├── E/
│   ├── I/
│   ├── O/
│   └── U/


## Requisitos del Proyecto

1. **Preprocesamiento de Imágenes**
   - Cargar imágenes de vocales
   - Convertir a vector de características (aplanar matriz de píxeles)
   - Normalizar datos

2. **Modelado y Optimización**
   - Modelos clasificadores utilizados Regresión Logística y SVM
   - Implementar Validación Cruzada
   - Optimización de hiperparámetros

3. **Análisis Estadístico**
   - Generar Matriz de Confusión
   - Identificar pares de vocales difíciles de distinguir

4. **Razonamiento Probabilístico**
   - Mostrar probabilidad de confianza para cada clase
   - Documentar casos de predicción incierta

## Instalación

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
# En Windows:
venv\Scripts\activate
# En Linux/Mac:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

## Uso

```bash
# Entrenar modelos
python main.py --train

# Ejecutar demostración
python demo/app.py
```