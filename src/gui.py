"""
Interfaz Gráfica de Usuario (GUI)
Aplicación desktop para clasificación de textos clásicos
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
from prediction import ClasificadorTextosClasicos
import os
import sys


class AplicacionClasificacion:
    """Aplicación GUI para clasificación de textos clásicos"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Clasificador Semántico de Textos Clásicos")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        # Configurar estilo
        self.configurar_estilo()
        
        # Clasificador (se carga cuando sea necesario)
        self.clasificador = None
        self.modelo_cargado = False
        
        # Crear interfaz
        self.crear_interfaz()
        
        # Intentar cargar modelo al inicio
        self.cargar_modelo()
    
    def configurar_estilo(self):
        """Configura el estilo visual de la aplicación"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Colores personalizados
        self.color_principal = "#2c3e50"
        self.color_secundario = "#3498db"
        self.color_exito = "#27ae60"
        self.color_fondo = "#ecf0f1"
        
        # Configurar estilos
        style.configure('TFrame', background=self.color_fondo)
        style.configure('TLabel', background=self.color_fondo, font=('Segoe UI', 10))
        style.configure('TButton', font=('Segoe UI', 10))
        style.configure('Title.TLabel', font=('Segoe UI', 16, 'bold'), 
                       background=self.color_fondo, foreground=self.color_principal)
        style.configure('Header.TLabel', font=('Segoe UI', 12, 'bold'),
                       background=self.color_fondo, foreground=self.color_principal)
    
    def crear_interfaz(self):
        """Crea todos los componentes de la interfaz"""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Título
        title_label = ttk.Label(
            main_frame,
            text="Clasificador Semántico de Textos Clásicos",
            style='Title.TLabel'
        )
        title_label.pack(pady=(0, 20))
        
        # Frame de estado del modelo
        status_frame = ttk.LabelFrame(main_frame, text="Estado del Modelo", padding="10")
        status_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.status_label = ttk.Label(
            status_frame,
            text="Cargando modelo...",
            font=('Segoe UI', 9)
        )
        self.status_label.pack(side=tk.LEFT)
        
        btn_recargar = ttk.Button(
            status_frame,
            text="Recargar Modelo",
            command=self.cargar_modelo
        )
        btn_recargar.pack(side=tk.RIGHT)
        
        # Frame de entrada de texto
        input_frame = ttk.LabelFrame(main_frame, text="Ingrese el Texto a Clasificar", padding="10")
        input_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 20))
        
        # Área de texto con scroll
        self.text_input = scrolledtext.ScrolledText(
            input_frame,
            wrap=tk.WORD,
            width=80,
            height=15,
            font=('Segoe UI', 11),
            bg='white',
            fg='#2c3e50'
        )
        self.text_input.pack(fill=tk.BOTH, expand=True)
        
        # Texto de ayuda
        help_text = "Ingrese un fragmento de texto clásico en el área superior. Luego haga clic en 'Clasificar'."
        help_label = ttk.Label(
            input_frame,
            text=help_text,
            font=('Segoe UI', 8),
            foreground='#7f8c8d'
        )
        help_label.pack(pady=(5, 0))
        
        # Frame de botones
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(0, 20))
        
        btn_clasificar = ttk.Button(
            button_frame,
            text="🔍 Clasificar Texto",
            command=self.clasificar_texto,
            width=20
        )
        btn_clasificar.pack(side=tk.LEFT, padx=(0, 10))
        
        btn_limpiar = ttk.Button(
            button_frame,
            text="🗑️ Limpiar",
            command=self.limpiar_texto,
            width=15
        )
        btn_limpiar.pack(side=tk.LEFT, padx=(0, 10))
        
        btn_cargar_archivo = ttk.Button(
            button_frame,
            text="📁 Cargar desde Archivo",
            command=self.cargar_desde_archivo,
            width=20
        )
        btn_cargar_archivo.pack(side=tk.LEFT)
        
        # Frame de resultados
        result_frame = ttk.LabelFrame(main_frame, text="Resultado de la Clasificación", padding="15")
        result_frame.pack(fill=tk.BOTH, expand=True)
        
        # Categoría predicha
        categoria_frame = ttk.Frame(result_frame)
        categoria_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(
            categoria_frame,
            text="Categoría:",
            style='Header.TLabel'
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.categoria_label = ttk.Label(
            categoria_frame,
            text="---",
            font=('Segoe UI', 14, 'bold'),
            foreground=self.color_secundario
        )
        self.categoria_label.pack(side=tk.LEFT)
        
        # Confianza
        confianza_frame = ttk.Frame(result_frame)
        confianza_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(
            confianza_frame,
            text="Nivel de Confianza:",
            style='Header.TLabel'
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.confianza_label = ttk.Label(
            confianza_frame,
            text="---",
            font=('Segoe UI', 12),
            foreground=self.color_exito
        )
        self.confianza_label.pack(side=tk.LEFT)
        
        # Barra de progreso de confianza
        self.confianza_progress = ttk.Progressbar(
            result_frame,
            length=400,
            mode='determinate',
            maximum=100
        )
        self.confianza_progress.pack(fill=tk.X, pady=(0, 15))
        
        # Probabilidades por categoría
        ttk.Label(
            result_frame,
            text="Probabilidades por Categoría:",
            style='Header.TLabel'
        ).pack(anchor=tk.W, pady=(0, 10))
        
        self.probabilidades_frame = ttk.Frame(result_frame)
        self.probabilidades_frame.pack(fill=tk.BOTH, expand=True)
        
        # Inicializar labels de probabilidades
        self.prob_labels = {}
    
    def cargar_modelo(self):
        """Carga el modelo en un hilo separado para no bloquear la UI"""
        def cargar():
            try:
                self.status_label.config(text="Cargando modelo...", foreground='orange')
                self.clasificador = ClasificadorTextosClasicos()
                self.modelo_cargado = True
                self.status_label.config(
                    text="✓ Modelo cargado exitosamente",
                    foreground='green'
                )
            except FileNotFoundError as e:
                self.modelo_cargado = False
                self.status_label.config(
                    text="⚠ Error: Modelo no encontrado. Ejecute el entrenamiento primero.",
                    foreground='red'
                )
                messagebox.showerror(
                    "Error",
                    "No se encontró el modelo entrenado.\n\n"
                    "Por favor, ejecute primero:\n"
                    "python src/model_training.py"
                )
            except Exception as e:
                self.modelo_cargado = False
                self.status_label.config(
                    text=f"⚠ Error al cargar modelo: {str(e)}",
                    foreground='red'
                )
                messagebox.showerror("Error", f"Error al cargar el modelo:\n{str(e)}")
        
        threading.Thread(target=cargar, daemon=True).start()
    
    def clasificar_texto(self):
        """Clasifica el texto ingresado"""
        if not self.modelo_cargado or self.clasificador is None:
            messagebox.showwarning(
                "Modelo no disponible",
                "El modelo no está cargado. Por favor, espere a que se cargue o recárguelo."
            )
            return
        
        texto = self.text_input.get("1.0", tk.END).strip()
        
        if not texto or len(texto) < 10:
            messagebox.showwarning(
                "Texto muy corto",
                "Por favor, ingrese un texto de al menos 10 caracteres."
            )
            return
        
        # Mostrar procesando
        self.categoria_label.config(text="Procesando...")
        self.confianza_label.config(text="---")
        self.confianza_progress['value'] = 0
        self.root.update()
        
        # Realizar predicción
        try:
            categoria, confianza, probabilidades = self.clasificador.predecir(
                texto, return_probs=True
            )
            
            # Actualizar resultados
            self.categoria_label.config(text=categoria)
            confianza_porcentaje = confianza * 100
            self.confianza_label.config(
                text=f"{confianza_porcentaje:.2f}%"
            )
            self.confianza_progress['value'] = confianza_porcentaje
            
            # Actualizar probabilidades
            self.actualizar_probabilidades(probabilidades)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al clasificar el texto:\n{str(e)}")
            self.categoria_label.config(text="Error")
            self.confianza_label.config(text="---")
    
    def actualizar_probabilidades(self, probabilidades):
        """Actualiza la visualización de probabilidades por categoría"""
        # Limpiar frame anterior
        for widget in self.probabilidades_frame.winfo_children():
            widget.destroy()
        
        # Ordenar por probabilidad descendente
        probs_ordenadas = sorted(
            probabilidades.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Crear barras de progreso para cada categoría
        for categoria, prob in probs_ordenadas:
            frame_cat = ttk.Frame(self.probabilidades_frame)
            frame_cat.pack(fill=tk.X, pady=5)
            
            label_cat = ttk.Label(
                frame_cat,
                text=f"{categoria}:",
                width=30,
                anchor=tk.W
            )
            label_cat.pack(side=tk.LEFT, padx=(0, 10))
            
            progress = ttk.Progressbar(
                frame_cat,
                length=300,
                mode='determinate',
                maximum=100
            )
            progress['value'] = prob * 100
            progress.pack(side=tk.LEFT, padx=(0, 10))
            
            label_prob = ttk.Label(
                frame_cat,
                text=f"{prob*100:.2f}%",
                width=10
            )
            label_prob.pack(side=tk.LEFT)
    
    def limpiar_texto(self):
        """Limpia el área de texto"""
        self.text_input.delete("1.0", tk.END)
        self.categoria_label.config(text="---")
        self.confianza_label.config(text="---")
        self.confianza_progress['value'] = 0
        
        # Limpiar probabilidades
        for widget in self.probabilidades_frame.winfo_children():
            widget.destroy()
    
    def cargar_desde_archivo(self):
        """Carga texto desde un archivo"""
        archivo = filedialog.askopenfilename(
            title="Seleccionar archivo de texto",
            filetypes=[
                ("Archivos de texto", "*.txt"),
                ("Todos los archivos", "*.*")
            ]
        )
        
        if archivo:
            try:
                with open(archivo, 'r', encoding='utf-8') as f:
                    contenido = f.read()
                    self.text_input.delete("1.0", tk.END)
                    self.text_input.insert("1.0", contenido)
            except Exception as e:
                messagebox.showerror("Error", f"Error al leer el archivo:\n{str(e)}")


def main():
    """Función principal de la aplicación GUI"""
    root = tk.Tk()
    app = AplicacionClasificacion(root)
    root.mainloop()


if __name__ == '__main__':
    # Añadir el directorio src al path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

