# Cargar y preparar imagenes de vocales
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Configuración
CARPETA_DATOS = "datos"
VOCALES = ['A', 'E', 'I', 'O', 'U']
TAMAÑO_IMAGEN = (28, 28)  # Tamaño estándar para todas las imágenes

def contar_imagenes():
    """Cuenta cuántas imágenes hay de cada vocal"""
    print("CONTEO DE IMÁGENES")
    print("=" * 30)
    total = 0
    
    for vocal in VOCALES:
        carpeta = os.path.join(CARPETA_DATOS, vocal)
        if os.path.exists(carpeta):
            imagenes = [f for f in os.listdir(carpeta) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            cantidad = len(imagenes)
            total += cantidad
            print(f"Vocal {vocal}: {cantidad} imágenes")
        else:
            print(f"Vocal {vocal}: ¡Carpeta no encontrada!")
    
    print(f"\nTotal: {total} imágenes")
    return total

def cargar_imagen(ruta_imagen):
    """Carga y procesa una imagen individual"""    
    img = Image.open(ruta_imagen).convert('L')  # Convertir a escala de grises    
    # Redimensionar a tamaño estándar
    img = img.resize(TAMAÑO_IMAGEN, Image.Resampling.LANCZOS)        
    img_array = np.array(img) / 255.0    
    img_plana = img_array.flatten()
    
    return img_plana

def cargar_dataset():
    """Carga todas las imágenes y las prepara"""
    print("\nCARGANDO DATASET...")
    print("=" * 30)
    
    X = []  # Imágenes
    y = []  # Etiquetas (0=A, 1=E, 2=I, 3=O, 4=U)
    
    for idx, vocal in enumerate(VOCALES):
        carpeta = os.path.join(CARPETA_DATOS, vocal)
        if not os.path.exists(carpeta):
            continue
            
        archivos = [f for f in os.listdir(carpeta) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"\nCargando {vocal}...")
        for archivo in archivos:
            try:
                ruta = os.path.join(carpeta, archivo)
                imagen = cargar_imagen(ruta)
                X.append(imagen)
                y.append(idx)
            except Exception as e:
                print(f"  Error con {archivo}: {e}")
        
        print(f"  - {len(archivos)} imágenes cargadas")
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nDataset cargado exitosamente")
    print(f"  - Forma de X: {X.shape}")
    print(f"  - Forma de y: {y.shape}")
    
    return X, y

def visualizar_muestras(X, y, n_muestras=5):
    """Visualiza algunas muestras del dataset"""
    plt.figure(figsize=(12, 8))
    
    for i, vocal in enumerate(VOCALES):
        # Encontrar índices de esta vocal
        indices = np.where(y == i)[0]
        
        # Seleccionar algunas muestras aleatorias
        if len(indices) > 0:
            muestras = np.random.choice(indices, 
                                      min(n_muestras, len(indices)), 
                                      replace=False)
            
            for j, idx in enumerate(muestras):
                plt.subplot(5, n_muestras, i * n_muestras + j + 1)                
                img = X[idx].reshape(28, 28)
                plt.imshow(img, cmap='gray')
                plt.axis('off')
                if j == 0:
                    plt.ylabel(vocal, fontsize=14, rotation=0)
    
    plt.suptitle('Muestras del Dataset', fontsize=16)
    plt.tight_layout()
    plt.show()

def dividir_datos(X, y, test_size=0.2, random_state=42):
    """Divide los datos en entrenamiento y prueba"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nDIVISIÓN DE DATOS")
    print("=" * 30)
    print(f"Entrenamiento: {len(X_train)} imágenes")
    print(f"Prueba: {len(X_test)} imágenes")
    print(f"Proporción: {(1-test_size)*100:.0f}% / {test_size*100:.0f}%")
    
    # Mostrar distribución por clase
    print("\nDistribución en entrenamiento:")
    for i, vocal in enumerate(VOCALES):
        cantidad = np.sum(y_train == i)
        print(f"  {vocal}: {cantidad} imágenes")
    
    return X_train, X_test, y_train, y_test

# Ejecutar el proceso
if __name__ == "__main__":
    # 1. Contar imágenes
    total = contar_imagenes()
    
    if total == 0:
        print("\nERROR No se encontraron imágenes.")
        print("Asegúrate de tener imágenes en las carpetas:")
        for vocal in VOCALES:
            print(f"  - datos/{vocal}/")
    else:
        # 2. Cargar dataset
        X, y = cargar_dataset()
        
        # 3. Visualizar algunas muestras
        print("\nVisualizando muestras...")
        visualizar_muestras(X, y)
        
        # 4. Dividir en entrenamiento y prueba
        X_train, X_test, y_train, y_test = dividir_datos(X, y)
        
        # Guardar los datos para usar después
        print("\nGuardando datos procesados...")
        np.save('X_train.npy', X_train)
        np.save('X_test.npy', X_test)
        np.save('y_train.npy', y_train)
        np.save('y_test.npy', y_test)
        print("Datos guardados como archivos .npy")
        
        print("\nDatos listos para entrenar los modelos")