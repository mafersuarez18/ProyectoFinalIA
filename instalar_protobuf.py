"""Script para instalar y verificar protobuf"""
import subprocess
import sys

print("Instalando protobuf...")
try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "protobuf", "--upgrade"])
    print("✓ protobuf instalado")
    
    # Verificar
    try:
        import google.protobuf
        print("✓ protobuf verificado correctamente")
    except ImportError:
        print("⚠ protobuf instalado pero no se puede importar")
        print("   Intente reiniciar Python/la aplicación")
except Exception as e:
    print(f"✗ Error instalando protobuf: {e}")

