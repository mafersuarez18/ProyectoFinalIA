"""
Script de prueba para la evaluación
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    from evaluation import evaluar_modelo
    print("Iniciando evaluación...")
    resultados = evaluar_modelo()
    if resultados:
        print("\n✓ Evaluación completada exitosamente")
        print(f"F1-Score: {resultados['f1_score']:.4f}")
    else:
        print("⚠ No se obtuvieron resultados")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

