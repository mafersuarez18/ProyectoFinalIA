"""
Script para verificar e instalar dependencias faltantes
"""

import subprocess
import sys

def instalar_paquete(paquete):
    """Instala un paquete usando pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", paquete, "--upgrade"])
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error instalando {paquete}: {e}")
        return False

def verificar_paquete(paquete):
    """Verifica si un paquete está instalado"""
    try:
        __import__(paquete)
        return True
    except ImportError:
        return False

print("="*60)
print("VERIFICACIÓN DE DEPENDENCIAS")
print("="*60)

# Verificar accelerate
print("\n1. Verificando accelerate...")
if verificar_paquete("accelerate"):
    import accelerate
    print(f"   ✓ accelerate instalado (versión: {accelerate.__version__})")
else:
    print("   ✗ accelerate NO está instalado")
    print("   Instalando accelerate...")
    if instalar_paquete("accelerate>=0.26.0"):
        print("   ✓ accelerate instalado correctamente")
    else:
        print("   ✗ Error al instalar accelerate")
        print("   Intente manualmente: pip install accelerate>=0.26.0")

# Verificar otras dependencias críticas
print("\n2. Verificando otras dependencias...")
dependencias = {
    "torch": "torch",
    "transformers": "transformers",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
}

for modulo, paquete in dependencias.items():
    if verificar_paquete(modulo):
        print(f"   ✓ {paquete} instalado")
    else:
        print(f"   ✗ {paquete} NO está instalado")

print("\n" + "="*60)
print("VERIFICACIÓN COMPLETADA")
print("="*60)

