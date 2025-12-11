# Clasificación Semántica de Textos Clásicos mediante LLMs

## 📋 Descripción

Sistema de Inteligencia Artificial basado en Modelos Masivos de Lenguaje (LLMs) para clasificar fragmentos de textos clásicos en tres categorías temáticas y filosóficas:

- **Areté**: Virtud y excelencia humana
- **Poder y Política**: Relaciones de poder y estructuras políticas
- **Relación entre Humanos y Dioses**: Interacciones entre lo divino y lo humano

El sistema utiliza fine-tuning de modelos BERT pre-entrenados en español para capturar los matices semánticos propios de la literatura clásica.

## 🏗️ Estructura del Proyecto

```
ProyectoFinalIA/
├── Dataset/                      # Archivos Excel originales
│   ├── 0.xlsx
│   ├── 1.xlsx
│   └── ...
├── database/                      # Base de datos SQLite y datos preprocesados
│   ├── textos_clasicos.db        # Base de datos principal
│   ├── train.csv                 # Conjunto de entrenamiento
│   ├── val.csv                   # Conjunto de validación
│   └── test.csv                  # Conjunto de prueba
├── models/                        # Modelos entrenados
│   └── clasificador_textos_clasicos/
│       ├── config.json
│       ├── pytorch_model.bin
│       ├── tokenizer_config.json
│       ├── vocab.txt
│       ├── label_encoder.pkl
│       ├── matriz_confusion.png
│       └── reporte_clasificacion.csv
├── src/
│   ├── data_ingestion.py         # Migración Excel → Base de datos
│   ├── preprocessing.py          # Preprocesamiento y balanceo
│   ├── model_training.py         # Entrenamiento del modelo
│   ├── evaluation.py             # Evaluación y métricas
│   ├── prediction.py             # Módulo de predicción
│   └── gui.py                    # Interfaz gráfica
├── train.py                      # Script principal de entrenamiento
├── gui.py                        # Script para ejecutar la GUI
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Este archivo
```

## 🚀 Instalación

### Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### Pasos de Instalación

1. **Clonar o descargar el repositorio**

2. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

**Nota:** La instalación puede tardar varios minutos debido a las dependencias de PyTorch y Transformers.

3. **Verificar la instalación:**
```bash
python -c "import torch; import transformers; print('✓ Dependencias instaladas correctamente')"
```

## 📊 Uso del Sistema

### Opción 1: Pipeline Completo (Recomendado)

Ejecutar el pipeline completo de entrenamiento:

```bash
python train.py
```

Este script ejecuta automáticamente:
1. Ingesta de datos desde Excel a base de datos
2. Preprocesamiento y balanceo de clases
3. Entrenamiento del modelo
4. Evaluación con métricas completas

### Opción 2: Pasos Individuales

Si prefiere ejecutar cada paso por separado:

1. **Ingesta de datos:**
```bash
python src/data_ingestion.py
```

2. **Preprocesamiento:**
```bash
python src/preprocessing.py
```

3. **Entrenamiento:**
```bash
python src/model_training.py
```

4. **Evaluación:**
```bash
python src/evaluation.py
```

### Interfaz Gráfica

Una vez entrenado el modelo, ejecutar la interfaz gráfica:

```bash
python gui.py
```

La GUI permite:
- Ingresar texto directamente o cargar desde archivo
- Obtener clasificación con nivel de confianza
- Ver probabilidades para todas las categorías
- Interfaz intuitiva para investigadores sin conocimientos técnicos

## 🔧 Configuración Avanzada

### Parámetros de Entrenamiento

Editar `src/model_training.py` para ajustar:

- `model_name`: Modelo pre-entrenado (por defecto: `dccuchile/bert-base-spanish-wwm-uncased`)
- `max_length`: Longitud máxima de secuencia (por defecto: 512)
- `batch_size`: Tamaño del batch (por defecto: 8)
- `learning_rate`: Tasa de aprendizaje (por defecto: 2e-5)
- `num_epochs`: Número de épocas (por defecto: 5)

### Estrategias de Balanceo

En `src/preprocessing.py`, puede cambiar la estrategia de balanceo:

- `'oversample'`: Sobremuestreo aleatorio (por defecto)
- `'undersample'`: Submuestreo aleatorio
- `'smote_tomek'`: Combinación SMOTE + Tomek
- `'none'`: Sin balanceo

## 📈 Métricas de Evaluación

El sistema calcula las siguientes métricas:

- **Accuracy (Precisión Global)**: Porcentaje de predicciones correctas
- **Precision (Precisión)**: Exactitud de las predicciones positivas
- **Recall (Sensibilidad)**: Capacidad de encontrar casos positivos
- **F1-Score**: Media armónica de precisión y recall

### Criterio de Aceptación

El modelo debe alcanzar un **F1-Score ≥ 0.8** en el conjunto de prueba para considerarse viable.

### Visualizaciones

Después de la evaluación, se generan:

- `models/matriz_confusion.png`: Matriz de confusión visual
- `models/reporte_clasificacion.csv`: Reporte detallado en CSV

## 🎨 Características de la Interfaz

- **Diseño Moderno**: Interfaz limpia y profesional
- **Feedback Visual**: Barras de progreso y colores indicativos
- **Información Detallada**: Probabilidades para todas las categorías
- **Fácil de Usar**: Sin necesidad de conocimientos técnicos
- **Carga de Archivos**: Soporte para cargar textos desde archivos .txt

## 🔍 Justificación de Decisiones Técnicas

### Modelo Base

Se utiliza **BERT en español** (`dccuchile/bert-base-spanish-wwm-uncased`) porque:
- Está pre-entrenado en español, capturando mejor la semántica del idioma
- Utiliza Whole Word Masking (WWM) para mejor comprensión contextual
- Ha demostrado excelente rendimiento en tareas de clasificación de texto

### Estrategia de Balanceo

Se utiliza **sobremuestreo aleatorio** porque:
- Preserva toda la información disponible
- Evita pérdida de datos que ocurre con submuestreo
- Es adecuado para datasets de texto donde la replicación no introduce ruido significativo

### Arquitectura

- **Fine-tuning** sobre modelo pre-entrenado en lugar de entrenamiento desde cero
- **Transfer Learning** aprovecha conocimiento previo del modelo
- **Early Stopping** previene sobreajuste
- **Precisión mixta (FP16)** cuando hay GPU disponible para acelerar entrenamiento

## 🐛 Solución de Problemas

### Error: "No se encuentra el modelo"

**Solución:** Ejecutar primero el entrenamiento:
```bash
python train.py
```

### Error: "CUDA out of memory"

**Solución:** Reducir `batch_size` en `src/model_training.py` (por ejemplo, a 4 o 2)

### Error: "ModuleNotFoundError"

**Solución:** Instalar dependencias:
```bash
pip install -r requirements.txt
```

### La GUI no se abre

**Solución:** Verificar que tkinter esté instalado:
```bash
python -m tkinter
```

En Linux, puede necesitar instalar:
```bash
sudo apt-get install python3-tk
```

## 📝 Notas Adicionales

- El entrenamiento puede tardar desde minutos hasta horas dependiendo del hardware
- Se recomienda usar GPU para entrenamiento más rápido
- Los modelos entrenados se guardan en `models/clasificador_textos_clasicos/`
- La base de datos SQLite se crea automáticamente en `database/textos_clasicos.db`

## 📄 Licencia

Este proyecto fue desarrollado como trabajo final de curso.

## 👥 Créditos

Desarrollado para el proyecto final de Inteligencia Artificial.

