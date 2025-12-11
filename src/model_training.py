"""
Módulo de Entrenamiento del Modelo
Fine-tuning de LLM (BERT/RoBERTa) para clasificación de textos clásicos
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import os
from tqdm import tqdm


class TextoDataset(Dataset):
    """Dataset personalizado para textos clásicos"""
    
    def __init__(self, textos, etiquetas, tokenizer, max_length=512):
        self.textos = textos
        self.etiquetas = etiquetas
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.textos)
    
    def __getitem__(self, idx):
        texto = str(self.textos[idx])
        etiqueta = self.etiquetas[idx]
        
        encoding = self.tokenizer(
            texto,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(etiqueta, dtype=torch.long)
        }


def cargar_datos_preprocesados():
    """Carga los datos preprocesados desde CSV"""
    train_df = pd.read_csv('database/train.csv')
    val_df = pd.read_csv('database/val.csv')
    test_df = pd.read_csv('database/test.csv')
    
    return train_df, val_df, test_df


def preparar_etiquetas(train_df, val_df, test_df):
    """Prepara y codifica las etiquetas"""
    label_encoder = LabelEncoder()
    
    # Ajustar con todas las categorías
    todas_categorias = pd.concat([train_df['categoria'], val_df['categoria'], test_df['categoria']])
    label_encoder.fit(todas_categorias)
    
    # Transformar
    train_labels = label_encoder.transform(train_df['categoria'])
    val_labels = label_encoder.transform(val_df['categoria'])
    test_labels = label_encoder.transform(test_df['categoria'])
    
    return train_labels, val_labels, test_labels, label_encoder


def entrenar_modelo(
    model_name='dccuchile/bert-base-spanish-wwm-uncased',
    max_length=512,
    batch_size=16,
    learning_rate=2e-5,
    num_epochs=5,
    output_dir='models/clasificador_textos_clasicos'
):
    """
    Entrena el modelo de clasificación
    
    Args:
        model_name: Nombre del modelo pre-entrenado (BERT español recomendado)
        max_length: Longitud máxima de secuencia
        batch_size: Tamaño del batch
        learning_rate: Tasa de aprendizaje
        num_epochs: Número de épocas
        output_dir: Directorio para guardar el modelo
    """
    print("="*60)
    print("ENTRENAMIENTO DEL MODELO")
    print("="*60)
    
    # Verificar GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDispositivo: {device}")
    
    # Cargar datos
    print("\n1. Cargando datos preprocesados...")
    train_df, val_df, test_df = cargar_datos_preprocesados()
    
    # Preparar etiquetas
    print("\n2. Preparando etiquetas...")
    train_labels, val_labels, test_labels, label_encoder = preparar_etiquetas(
        train_df, val_df, test_df
    )
    
    # Guardar label encoder
    import pickle
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print(f"   ✓ Categorías: {label_encoder.classes_}")
    
    # Cargar tokenizer y modelo
    print(f"\n3. Cargando modelo pre-entrenado: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    num_labels = len(label_encoder.classes_)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )
    model.to(device)
    
    # Crear datasets
    print("\n4. Creando datasets...")
    train_dataset = TextoDataset(
        train_df['texto_limpio'].values,
        train_labels,
        tokenizer,
        max_length=max_length
    )
    
    val_dataset = TextoDataset(
        val_df['texto_limpio'].values,
        val_labels,
        tokenizer,
        max_length=max_length
    )
    
    # Configurar argumentos de entrenamiento
    print("\n5. Configurando entrenamiento...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=min(100, len(train_df) // batch_size),  # Ajustar warmup según dataset
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=10,  # Reducido para ver progreso más frecuente
        eval_strategy='epoch',  # Cambiado de evaluation_strategy a eval_strategy
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        learning_rate=learning_rate,
        save_total_limit=3,
        fp16=torch.cuda.is_available(),  # Usar precisión mixta si hay GPU
        dataloader_pin_memory=False,  # Desactivar pin_memory en CPU para evitar warnings
    )
    
    # Métricas personalizadas
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted', zero_division=0
        )
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    # Crear trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # Entrenar
    print("\n6. Iniciando entrenamiento...")
    print("   (Esto puede tomar varios minutos/horas dependiendo del hardware)")
    
    train_result = trainer.train()
    
    # Guardar modelo final
    print("\n7. Guardando modelo...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n✓ Modelo guardado en: {output_dir}")
    print(f"✓ Pérdida final: {train_result.training_loss:.4f}")
    
    return trainer, label_encoder, test_df, test_labels


def main():
    """Función principal de entrenamiento"""
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Verificar que existen los datos preprocesados
    if not os.path.exists('database/train.csv'):
        print("⚠ Error: No se encuentran los datos preprocesados.")
        print("   Ejecute primero: python src/preprocessing.py")
        return
    
    # Entrenar modelo
    # Usando BERT español para mejor comprensión de textos clásicos
    trainer, label_encoder, test_df, test_labels = entrenar_modelo(
        model_name='dccuchile/bert-base-spanish-wwm-uncased',  # BERT español
        max_length=256,  # Reducido para acelerar entrenamiento en CPU
        batch_size=4,  # Reducido para evitar problemas de memoria y acelerar
        learning_rate=2e-5,
        num_epochs=3  # Reducido para entrenamiento más rápido (puede aumentar si es necesario)
    )
    
    print("\n" + "="*60)
    print("✓ ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print("\nEjecute: python src/evaluation.py para evaluar el modelo")


if __name__ == '__main__':
    main()

