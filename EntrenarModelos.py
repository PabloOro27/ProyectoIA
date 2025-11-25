# Entrenamiento de Modelos para Clasificación de Vocales
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Cargar los datos guardados
print("CARGANDO DATOS...")
print("=" * 50)
X_train = np.load('X_train.npy')
X_test = np.load('X_test.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

print(f"- Datos cargados")
print(f"  Entrenamiento: {X_train.shape}")
print(f"  Prueba: {X_test.shape}")

VOCALES = ['A', 'E', 'I', 'O', 'U']

# 1. REGRESIÓN LOGÍSTICA
# ============================================
print("\n" + "=" * 50)
print("MODELO 1: REGRESIÓN LOGÍSTICA")
print("=" * 50)

# Crear y entrenar el modelo
print("Entrenando...")
inicio = time.time()

modelo_lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    multi_class='ovr'  
)
modelo_lr.fit(X_train, y_train)

tiempo_lr = time.time() - inicio
print(f"- Entrenamiento completado en {tiempo_lr:.2f} segundos")

# Predicciones
y_pred_lr = modelo_lr.predict(X_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"\nPrecisión en prueba: {accuracy_lr:.2%}")

# probabilidades
probabilidades_lr = modelo_lr.predict_proba(X_test)


# 2. SVM (Support Vector Machine)
# ============================================
print("\n" + "=" * 50)
print("MODELO 2: SVM")
print("=" * 50)

# Crear y entrenar el modelo
print("Entrenando...")
inicio = time.time()

modelo_svm = SVC(
    kernel='rbf',  # Kernel RBF (Radial Basis Function)
    probability=True,  #activar para obtener probabilidades
    random_state=42
)
modelo_svm.fit(X_train, y_train)

tiempo_svm = time.time() - inicio
print(f"- Entrenamiento completado en {tiempo_svm:.2f} segundos")

# Predicciones
y_pred_svm = modelo_svm.predict(X_test)
accuracy_svm = accuracy_score(y_test, y_pred_svm)
print(f"\nPrecisión en prueba: {accuracy_svm:.2%}")

# Obtener probabilidades
probabilidades_svm = modelo_svm.predict_proba(X_test)


# 3. COMPARACIÓN DE MODELOS
# ============================================
print("\n" + "=" * 50)
print("COMPARACIÓN DE MODELOS")
print("=" * 50)
print(f"Regresión Logística: {accuracy_lr:.2%} (entrenado en {tiempo_lr:.2f}s)")
print(f"SVM: {accuracy_svm:.2%} (entrenado en {tiempo_svm:.2f}s)")

mejor_modelo = "Regresión Logística" if accuracy_lr > accuracy_svm else "SVM"
print(f"\n✓ Mejor modelo: {mejor_modelo}")


# 4. ANÁLISIS DE PROBABILIDADES
# ============================================
print("\n" + "=" * 50)
print("ANÁLISIS DE PROBABILIDADES - CASOS EJEMPLO")
print("=" * 50)

# Mostrar algunos ejemplos con sus probabilidades
n_ejemplos = 5
indices_ejemplo = np.random.choice(len(X_test), n_ejemplos, replace=False)

for i, idx in enumerate(indices_ejemplo):
    real = VOCALES[y_test[idx]]
    pred_lr = VOCALES[y_pred_lr[idx]]
    pred_svm = VOCALES[y_pred_svm[idx]]
    
    print(f"\nEjemplo {i+1}:")
    print(f"  Vocal real: {real}")
    print(f"  \nRegresión Logística predice: {pred_lr}")
    print("  Probabilidades:")
    for j, vocal in enumerate(VOCALES):
        prob = probabilidades_lr[idx, j]
        print(f"    {vocal}: {prob:.1%}")
    
    print(f"  \nSVM predice: {pred_svm}")
    print("  Probabilidades:")
    for j, vocal in enumerate(VOCALES):
        prob = probabilidades_svm[idx, j]
        print(f"    {vocal}: {prob:.1%}")


# 5. IDENTIFICAR CASOS INCIERTOS
# ============================================
print("\n" + "=" * 50)
print("CASOS INCIERTOS (Baja confianza)")
print("=" * 50)

# Encontrar casos donde el modelo no está seguro
# (diferencia entre las dos probabilidades más altas < 20%)
def encontrar_casos_inciertos(probabilidades, umbral=0.2):
    casos_inciertos = []
    for i in range(len(probabilidades)):
        probs_ordenadas = np.sort(probabilidades[i])[::-1]
        diferencia = probs_ordenadas[0] - probs_ordenadas[1]
        if diferencia < umbral:
            casos_inciertos.append(i)
    return casos_inciertos

inciertos_lr = encontrar_casos_inciertos(probabilidades_lr)
inciertos_svm = encontrar_casos_inciertos(probabilidades_svm)

print(f"\nRegresión Logística: {len(inciertos_lr)} casos inciertos de {len(X_test)}")
print(f"SVM: {len(inciertos_svm)} casos inciertos de {len(X_test)}")

# Mostrar un ejemplo de caso incierto
if len(inciertos_lr) > 0:
    idx_incierto = inciertos_lr[0]
    print(f"\nEjemplo de caso incierto (Regresión Logística):")
    print(f"  Vocal real: {VOCALES[y_test[idx_incierto]]}")
    print("  Probabilidades:")
    probs_con_vocales = [(VOCALES[i], probabilidades_lr[idx_incierto, i]) 
                         for i in range(len(VOCALES))]
    probs_con_vocales.sort(key=lambda x: x[1], reverse=True)
    for vocal, prob in probs_con_vocales:
        print(f"    {vocal}: {prob:.1%}")
    print("  → El modelo está indeciso entre las dos primeras opciones")


# 6. MATRICES DE CONFUSIÓN
# ============================================
print("\n" + "=" * 50)
print("GENERANDO MATRICES DE CONFUSIÓN...")

# Crear figura con dos subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Matriz de confusión para Regresión Logística
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', 
            xticklabels=VOCALES, yticklabels=VOCALES, ax=ax1)
ax1.set_title(f'Regresión Logística\n(Precisión: {accuracy_lr:.2%})')
ax1.set_xlabel('Predicción')
ax1.set_ylabel('Real')

# Matriz de confusión para SVM
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=VOCALES, yticklabels=VOCALES, ax=ax2)
ax2.set_title(f'SVM\n(Precisión: {accuracy_svm:.2%})')
ax2.set_xlabel('Predicción')
ax2.set_ylabel('Real')

plt.tight_layout()
plt.savefig('matrices_confusion.png', dpi=300, bbox_inches='tight')
plt.show()


# 7. GUARDAR MODELOS
# ============================================
print("\nGuardando modelos entrenados...")
import joblib

joblib.dump(modelo_lr, 'modelo_regresion_logistica.pkl')
joblib.dump(modelo_svm, 'modelo_svm.pkl')

print("- Modelos guardados como archivos .pkl")
print("\n¡ENTRENAMIENTO COMPLETADO!")