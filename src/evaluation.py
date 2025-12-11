"""
Módulo de Evaluación del Modelo
Calcula métricas: Matriz de Confusión, Precisión, Recall, F1-Score
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from tqdm import tqdm


def cargar_modelo(model_dir='models/clasificador_textos_clasicos'):
    """Carga el modelo y tokenizer entrenados"""
    import glob
    
    # Buscar el mejor checkpoint (el último)
    checkpoints = glob.glob(f'{model_dir}/checkpoint-*')
    if checkpoints:
        # Ordenar por número de checkpoint y tomar el último
        checkpoint_nums = [int(c.split('-')[-1]) for c in checkpoints]
        best_checkpoint = f"{model_dir}/checkpoint-{max(checkpoint_nums)}"
        print(f"Cargando modelo desde: {best_checkpoint}")
        model_path = best_checkpoint
    else:
        print(f"Cargando modelo desde: {model_dir}")
        model_path = model_dir
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Cargar label encoder (está en el directorio base)
    with open(f'{model_dir}/label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    return model, tokenizer, label_encoder


def predecir_batch(model, tokenizer, textos, device, batch_size=16, max_length=512):
    """Realiza predicciones en batch"""
    model.to(device)
    predictions = []
    
    for i in tqdm(range(0, len(textos), batch_size), desc="Prediciendo"):
        batch_textos = textos[i:i+batch_size]
        
        encoding = tokenizer(
            batch_textos,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        encoding = {k: v.to(device) for k, v in encoding.items()}
        
        with torch.no_grad():
            outputs = model(**encoding)
            logits = outputs.logits
            batch_predictions = torch.argmax(logits, dim=-1).cpu().numpy()
            predictions.extend(batch_predictions)
    
    return np.array(predictions)


def evaluar_modelo(model_dir='models/clasificador_textos_clasicos'):
    """
    Evalúa el modelo en el conjunto de prueba
    """
    print("="*60)
    print("EVALUACIÓN DEL MODELO")
    print("="*60)
    
    # Verificar que existe el modelo
    if not os.path.exists(model_dir):
        print(f"⚠ Error: No se encuentra el modelo en {model_dir}")
        print("   Ejecute primero: python src/model_training.py")
        return
    
    # Cargar modelo
    print("\n1. Cargando modelo...")
    model, tokenizer, label_encoder = cargar_modelo(model_dir)
    
    # Cargar datos de prueba
    print("\n2. Cargando datos de prueba...")
    test_df = pd.read_csv('database/test.csv')
    
    # Preparar etiquetas reales
    y_true = label_encoder.transform(test_df['categoria'])
    
    # Realizar predicciones
    print("\n3. Realizando predicciones...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    textos = test_df['texto_limpio'].values.tolist()
    
    y_pred = predecir_batch(model, tokenizer, textos, device)
    
    # Calcular métricas
    print("\n4. Calculando métricas...")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Métricas por clase
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Mostrar resultados
    print("\n" + "="*60)
    print("RESULTADOS DE EVALUACIÓN")
    print("="*60)
    
    print(f"\n📊 MÉTRICAS GLOBALES:")
    print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"   F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    print(f"\n📊 MÉTRICAS POR CLASE:")
    categorias = label_encoder.classes_
    for i, cat in enumerate(categorias):
        print(f"\n   {cat}:")
        print(f"      Precision: {precision_per_class[i]:.4f} ({precision_per_class[i]*100:.2f}%)")
        print(f"      Recall:    {recall_per_class[i]:.4f} ({recall_per_class[i]*100:.2f}%)")
        print(f"      F1-Score:  {f1_per_class[i]:.4f} ({f1_per_class[i]*100:.2f}%)")
    
    # Verificar criterio de aceptación
    print(f"\n{'='*60}")
    if f1 >= 0.8:
        print(f"✅ CRITERIO DE ACEPTACIÓN CUMPLIDO")
        print(f"   F1-Score ({f1:.4f}) >= 0.8")
    else:
        print(f"⚠️  CRITERIO DE ACEPTACIÓN NO CUMPLIDO")
        print(f"   F1-Score ({f1:.4f}) < 0.8")
        print(f"   Se recomienda ajustar hiperparámetros o aumentar datos")
    print("="*60)
    
    # Matriz de confusión
    print("\n5. Generando matriz de confusión...")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(categorias)))
    
    # Visualizar matriz de confusión
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=categorias,
        yticklabels=categorias,
        cbar_kws={'label': 'Cantidad'}
    )
    plt.title('Matriz de Confusión', fontsize=16, fontweight='bold')
    plt.ylabel('Etiqueta Real', fontsize=12)
    plt.xlabel('Etiqueta Predicha', fontsize=12)
    plt.tight_layout()
    
    # Guardar matriz
    os.makedirs('models', exist_ok=True)
    plt.savefig('models/matriz_confusion.png', dpi=300, bbox_inches='tight')
    print("   ✓ Matriz guardada en: models/matriz_confusion.png")
    
    # Reporte de clasificación
    print("\n6. Generando reporte de clasificación...")
    report = classification_report(
        y_true,
        y_pred,
        target_names=categorias,
        output_dict=True
    )
    
    # Guardar reporte
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv('models/reporte_clasificacion.csv')
    print("   ✓ Reporte guardado en: models/reporte_clasificacion.csv")
    
    # Mostrar reporte
    print("\n" + "="*60)
    print("REPORTE DE CLASIFICACIÓN")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=categorias))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report
    }


def main():
    """Función principal de evaluación"""
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    resultados = evaluar_modelo()
    
    if resultados:
        print("\n" + "="*60)
        print("✓ EVALUACIÓN COMPLETADA")
        print("="*60)


if __name__ == '__main__':
    main()

