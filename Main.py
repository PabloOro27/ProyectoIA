import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
import joblib

class ClasificadorVocales:
    def __init__(self):
        self.ventana = tk.Tk()
        self.ventana.title("Clasificador de Vocales")
        self.ventana.geometry("900x700")
        self.ventana.resizable(False, False)
        
        self.imagenActual = None
        self.modeloLr = None
        self.modeloSvm = None
        self.VOCALES = ['A', 'E', 'I', 'O', 'U']
        
        self.cargarModelos()
        self.crearInterfaz()
        
    def cargarModelos(self):
        try:
            self.modeloLr = joblib.load('modelo_regresion_logistica.pkl')
            self.modeloSvm = joblib.load('modelo_svm.pkl')
        except:
            messagebox.showerror("Error", "No se encontraron los modelos")
            self.ventana.destroy()
    
    def crearInterfaz(self):
        # Titulo
        tk.Label(self.ventana, text="Clasificador de Vocales", font=("Arial", 24, "bold")).pack(pady=10)
        tk.Label(self.ventana, text="Universidad de Occidente - Inteligencia Artificial", font=("Arial", 12)).pack()
        
        # Frame principal
        framePrincipal = tk.Frame(self.ventana)
        framePrincipal.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        # Frame izquierdo para imagenes y botones
        frameIzquierdo = tk.Frame(framePrincipal)
        frameIzquierdo.pack(side=tk.LEFT, fill=tk.BOTH, padx=10)
        
        # Botones
        tk.Button(
            frameIzquierdo,
            text="Cargar Imagen",
            command=self.cargarImagen,
            font=("Arial", 12),
            bg="#4CAF50",
            fg="white",
            width=20,
            height=2
        ).pack(pady=10)
        
        self.btnClasificar = tk.Button(
            frameIzquierdo,
            text="Clasificar",
            command=self.clasificar,
            font=("Arial", 12),
            bg="#2196F3",
            fg="white",
            width=20,
            height=2,
            state="disabled"
        )
        self.btnClasificar.pack(pady=5)
        
        # Frame para imagenes
        frameImagenes = tk.Frame(frameIzquierdo)
        frameImagenes.pack(pady=20)
        
        # Imagen original
        tk.Label(frameImagenes, text="Imagen Original", font=("Arial", 10, "bold")).grid(row=0, column=0, padx=10)
        self.labelImagen = tk.Label(frameImagenes, bg="white", relief=tk.SUNKEN, bd=2)
        self.labelImagen.grid(row=1, column=0, padx=10)
        
        # Imagen procesada
        tk.Label(frameImagenes, text="Procesada (28x28)", font=("Arial", 10, "bold")).grid(row=0, column=1, padx=10)
        self.labelProcesada = tk.Label(frameImagenes, bg="white", relief=tk.SUNKEN, bd=2)
        self.labelProcesada.grid(row=1, column=1, padx=10)
        
        # Frame derecho para resultados
        frameDerecho = tk.Frame(framePrincipal)
        frameDerecho.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)
        
        tk.Label(frameDerecho, text="Resultados", font=("Arial", 14, "bold")).pack()
        
        # Area de texto con scrollbar
        frameTexto = tk.Frame(frameDerecho)
        frameTexto.pack(fill=tk.BOTH, expand=True, pady=10)
        
        scrollbar = tk.Scrollbar(frameTexto)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.textoResultados = tk.Text(
            frameTexto,
            height=25,
            width=50,
            font=("Courier", 10),
            yscrollcommand=scrollbar.set
        )
        self.textoResultados.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.textoResultados.yview)
    
    def procesarImagen(self, ruta):
        img = Image.open(ruta).convert('L')
        img28 = img.resize((28, 28), Image.Resampling.LANCZOS)
        imgArray = np.array(img28) / 255.0
        imgPlana = imgArray.flatten().reshape(1, -1)
        return img, img28, imgPlana
    
    def cargarImagen(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen",
            filetypes=[("Imagenes", "*.png *.jpg *.jpeg")]
        )
        
        if ruta:
            imgOriginal, img28, imgModelo = self.procesarImagen(ruta)
            self.imagenActual = imgModelo
            
            # Mostrar imagen original
            imgDisplay = imgOriginal.resize((200, 200), Image.Resampling.LANCZOS)
            imgTk = ImageTk.PhotoImage(imgDisplay)
            self.labelImagen.config(image=imgTk, width=200, height=200)
            self.labelImagen.image = imgTk
            
            # Mostrar imagen procesada
            img28Display = img28.resize((100, 100), Image.Resampling.NEAREST)
            img28Tk = ImageTk.PhotoImage(img28Display)
            self.labelProcesada.config(image=img28Tk, width=100, height=100)
            self.labelProcesada.image = img28Tk
            
            self.textoResultados.delete(1.0, tk.END)
            self.btnClasificar.config(state="normal")
    
    def clasificar(self):
        if self.imagenActual is None:
            return
        
        self.textoResultados.delete(1.0, tk.END)
        
        # Regresion Logistica
        predLr = self.modeloLr.predict(self.imagenActual)[0]
        probLr = self.modeloLr.predict_proba(self.imagenActual)[0]
        
        self.textoResultados.insert(tk.END, "=" * 50 + "\n")
        self.textoResultados.insert(tk.END, "REGRESION LOGISTICA\n")
        self.textoResultados.insert(tk.END, "=" * 50 + "\n\n")
        self.textoResultados.insert(tk.END, f"Prediccion: {self.VOCALES[predLr]}\n")
        self.textoResultados.insert(tk.END, f"Confianza: {probLr[predLr]*100:.1f}%\n\n")
        
        self.textoResultados.insert(tk.END, "Probabilidades:\n")
        for i, vocal in enumerate(self.VOCALES):
            self.textoResultados.insert(tk.END, f"  {vocal}: {probLr[i]*100:.1f}%\n")
        
        # SVM
        predSvm = self.modeloSvm.predict(self.imagenActual)[0]
        probSvm = self.modeloSvm.predict_proba(self.imagenActual)[0]
        
        self.textoResultados.insert(tk.END, "\n" + "=" * 50 + "\n")
        self.textoResultados.insert(tk.END, "SVM\n")
        self.textoResultados.insert(tk.END, "=" * 50 + "\n\n")
        self.textoResultados.insert(tk.END, f"Prediccion: {self.VOCALES[predSvm]}\n")
        self.textoResultados.insert(tk.END, f"Confianza: {probSvm[predSvm]*100:.1f}%\n\n")
        
        self.textoResultados.insert(tk.END, "Probabilidades:\n")
        for i, vocal in enumerate(self.VOCALES):
            self.textoResultados.insert(tk.END, f"  {vocal}: {probSvm[i]*100:.1f}%\n")
        
        # Detectar incertidumbre
        probOrdenadasLr = np.sort(probLr)[::-1]
        diferenciaLr = probOrdenadasLr[0] - probOrdenadasLr[1]
        
        probOrdenadasSvm = np.sort(probSvm)[::-1]
        diferenciaSvm = probOrdenadasSvm[0] - probOrdenadasSvm[1]
        
        if diferenciaLr < 0.2 or diferenciaSvm < 0.2:
            self.textoResultados.insert(tk.END, "\n" + "=" * 50 + "\n")
            self.textoResultados.insert(tk.END, "CASO INCIERTO DETECTADO\n")
            self.textoResultados.insert(tk.END, "=" * 50 + "\n\n")
            
            if diferenciaLr < 0.2:
                indices = np.argsort(probLr)[::-1][:2]
                self.textoResultados.insert(tk.END, f"Regresion Logistica duda entre:\n")
                self.textoResultados.insert(tk.END, f"  {self.VOCALES[indices[0]]} ({probLr[indices[0]]*100:.1f}%)\n")
                self.textoResultados.insert(tk.END, f"  {self.VOCALES[indices[1]]} ({probLr[indices[1]]*100:.1f}%)\n\n")
            
            if diferenciaSvm < 0.2:
                indices = np.argsort(probSvm)[::-1][:2]
                self.textoResultados.insert(tk.END, f"SVM duda entre:\n")
                self.textoResultados.insert(tk.END, f"  {self.VOCALES[indices[0]]} ({probSvm[indices[0]]*100:.1f}%)\n")
                self.textoResultados.insert(tk.END, f"  {self.VOCALES[indices[1]]} ({probSvm[indices[1]]*100:.1f}%)\n")
    
    def ejecutar(self):
        self.ventana.mainloop()

if __name__ == "__main__":
    app = ClasificadorVocales()
    app.ejecutar()