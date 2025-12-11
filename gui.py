"""
Script para ejecutar la interfaz gráfica
"""

import os
import sys

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.gui import main

if __name__ == '__main__':
    main()

