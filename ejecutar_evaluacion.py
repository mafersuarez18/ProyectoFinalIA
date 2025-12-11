"""
Script para ejecutar evaluación con salida forzada
"""
import sys
import os

# Forzar salida sin buffering
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("Iniciando evaluación del modelo...", flush=True)

try:
    from evaluation import evaluar_modelo
    
    resultados = evaluar_modelo()
    
    if resultados:
        print("\n" + "="*60, flush=True)
        print("✓ EVALUACIÓN COMPLETADA", flush=True)
        print("="*60, flush=True)
        print(f"\nF1-Score final: {resultados['f1_score']:.4f}", flush=True)
    else:
        print("\n⚠ No se obtuvieron resultados", flush=True)
        
except Exception as e:
    print(f"\n✗ Error durante la evaluación: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

