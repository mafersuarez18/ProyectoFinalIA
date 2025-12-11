"""
Script para limpiar la base de datos y empezar de nuevo
"""

import os

db_path = 'database/textos_clasicos.db'

if os.path.exists(db_path):
    os.remove(db_path)
    print(f"✓ Base de datos eliminada: {db_path}")
else:
    print(f"⚠ La base de datos no existe: {db_path}")

# También limpiar archivos CSV preprocesados
csv_files = ['database/train.csv', 'database/val.csv', 'database/test.csv']
for csv_file in csv_files:
    if os.path.exists(csv_file):
        os.remove(csv_file)
        print(f"✓ Archivo eliminado: {csv_file}")

print("\n✓ Limpieza completada. Puede ejecutar 'python train.py' nuevamente.")

