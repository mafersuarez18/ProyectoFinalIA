"""
Módulo de Predicción
Carga el modelo entrenado y realiza predicciones sobre nuevos textos
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle
import os
import re


def limpiar_texto(texto):
    """Limpia el texto de entrada (mismo proceso que en preprocesamiento)"""
    if not isinstance(texto, str):
        texto = str(texto)
    
    texto = texto.lower()
    texto = re.sub(r'[^\w\sáéíóúñü.,;:!?¿¡]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto)
    texto = texto.strip()
    
    return texto


class ClasificadorTextosClasicos:
    """Clasificador de textos clásicos"""
    
    def __init__(self, model_dir='models/clasificador_textos_clasicos'):
        """
        Inicializa el clasificador cargando el modelo entrenado
        
        Args:
            model_dir: Directorio donde está guardado el modelo
        """
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.max_length = 512
        
        self._cargar_modelo()
    
    def _cargar_modelo(self):
        """Carga el modelo, tokenizer y label encoder"""
        import glob
        
        # Verificar que el directorio existe
        if not os.path.exists(self.model_dir):
            raise FileNotFoundError(
                f"No se encuentra el modelo en {self.model_dir}. "
                "Ejecute primero el entrenamiento."
            )
        
        # Buscar el mejor checkpoint (el último)
        model_path = None
        checkpoints = glob.glob(os.path.join(self.model_dir, 'checkpoint-*'))
        
        if checkpoints:
            # Ordenar por número de checkpoint y tomar el último
            try:
                checkpoint_nums = []
                for c in checkpoints:
                    try:
                        num = int(os.path.basename(c).split('-')[-1])
                        checkpoint_nums.append((num, c))
                    except ValueError:
                        continue
                
                if checkpoint_nums:
                    checkpoint_nums.sort(key=lambda x: x[0])
                    best_checkpoint = checkpoint_nums[-1][1]
                    if os.path.exists(os.path.join(best_checkpoint, 'config.json')):
                        model_path = best_checkpoint
                        print(f"Cargando modelo desde: {model_path}")
            except Exception as e:
                print(f"Advertencia al buscar checkpoints: {e}")
        
        # Si no se encontró checkpoint, intentar cargar desde el directorio base
        if model_path is None:
            config_path = os.path.join(self.model_dir, 'config.json')
            if os.path.exists(config_path):
                model_path = self.model_dir
                print(f"Cargando modelo desde: {model_path}")
            else:
                raise FileNotFoundError(
                    f"No se encuentra el modelo en {self.model_dir}. "
                    "Ejecute primero el entrenamiento: python train.py"
                )
        
        # Verificar que model_path no es None antes de usarlo
        if model_path is None or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Ruta del modelo inválida: {model_path}"
            )
        
        # Cargar tokenizer y modelo
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Cargar label encoder (está en el directorio base)
        label_encoder_path = os.path.join(self.model_dir, 'label_encoder.pkl')
        if not os.path.exists(label_encoder_path):
            raise FileNotFoundError(
                f"No se encuentra label_encoder.pkl en {self.model_dir}"
            )
        
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print("✓ Modelo cargado exitosamente")
    
    def predecir(self, texto, return_probs=False):
        """
        Realiza una predicción sobre un texto
        
        Args:
            texto: Texto a clasificar
            return_probs: Si True, retorna también las probabilidades
        
        Returns:
            Si return_probs=False: (categoria, confianza)
            Si return_probs=True: (categoria, confianza, probabilidades_dict)
        """
        # Limpiar texto
        texto_limpio = limpiar_texto(texto)
        
        # Tokenizar
        encoding = self.tokenizer(
            texto_limpio,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        
        # Predecir
        with torch.no_grad():
            outputs = self.model(**encoding)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][predicted_class].item()
        
        # Decodificar categoría
        categoria = self.label_encoder.inverse_transform([predicted_class])[0]
        
        if return_probs:
            # Obtener probabilidades para todas las clases
            probs_dict = {}
            for i, cat in enumerate(self.label_encoder.classes_):
                probs_dict[cat] = probs[0][i].item()
            
            return categoria, confidence, probs_dict
        
        return categoria, confidence


def main():
    """Función de prueba"""
    try:
        clasificador = ClasificadorTextosClasicos()
        
        # Texto de ejemplo
        texto_ejemplo = """
        La virtud es el camino hacia la excelencia humana. 
        Solo mediante la práctica constante de la areté podemos alcanzar 
        la plenitud de nuestras capacidades.
        """
        
        categoria, confianza = clasificador.predecir(texto_ejemplo)
        print(f"\nTexto: {texto_ejemplo[:50]}...")
        print(f"Categoría: {categoria}")
        print(f"Confianza: {confianza*100:.2f}%")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == '__main__':
    main()

