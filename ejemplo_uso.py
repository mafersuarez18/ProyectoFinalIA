"""
Script de ejemplo para usar el clasificador programáticamente
"""

import os
import sys

# Añadir src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.prediction import ClasificadorTextosClasicos


def main():
    """Ejemplo de uso del clasificador"""
    
    print("="*60)
    print("EJEMPLO DE USO DEL CLASIFICADOR")
    print("="*60)
    
    try:
        # Cargar clasificador
        print("\nCargando modelo...")
        clasificador = ClasificadorTextosClasicos()
        
        # Textos de ejemplo para cada categoría
        ejemplos = [
            {
                "texto": """
                La virtud es el camino hacia la excelencia humana. 
                Solo mediante la práctica constante de la areté podemos alcanzar 
                la plenitud de nuestras capacidades y realizar nuestro potencial.
                """,
                "categoria_esperada": "Areté"
            },
            {
                "texto": """
                El rey gobernaba con mano firme sobre sus súbditos. 
                La política del estado se basaba en el poder absoluto 
                y la sumisión de los ciudadanos a la autoridad.
                """,
                "categoria_esperada": "Poder y Política"
            },
            {
                "texto": """
                Los dioses observaban desde el Olimpo las acciones de los mortales. 
                Zeus decidía el destino de los hombres según su voluntad divina, 
                mientras los humanos ofrecían sacrificios para ganar su favor.
                """,
                "categoria_esperada": "Relación entre Humanos y Dioses"
            }
        ]
        
        # Clasificar cada ejemplo
        print("\n" + "="*60)
        print("CLASIFICACIÓN DE EJEMPLOS")
        print("="*60)
        
        for i, ejemplo in enumerate(ejemplos, 1):
            texto = ejemplo["texto"].strip()
            categoria_esperada = ejemplo["categoria_esperada"]
            
            print(f"\n--- Ejemplo {i} ---")
            print(f"Texto: {texto[:80]}...")
            print(f"Categoría esperada: {categoria_esperada}")
            
            # Realizar predicción
            categoria, confianza, probabilidades = clasificador.predecir(
                texto, return_probs=True
            )
            
            print(f"\nResultado:")
            print(f"  Categoría predicha: {categoria}")
            print(f"  Confianza: {confianza*100:.2f}%")
            
            # Mostrar todas las probabilidades
            print(f"\n  Probabilidades:")
            for cat, prob in sorted(probabilidades.items(), key=lambda x: x[1], reverse=True):
                barra = "█" * int(prob * 20)
                print(f"    {cat:35s} {prob*100:5.2f}% {barra}")
            
            # Verificar si coincide
            if categoria == categoria_esperada:
                print(f"  ✓ Correcto!")
            else:
                print(f"  ✗ No coincide (esperado: {categoria_esperada})")
        
        print("\n" + "="*60)
        print("✓ Ejemplo completado")
        print("="*60)
        
    except FileNotFoundError:
        print("\n⚠ Error: No se encuentra el modelo entrenado.")
        print("   Ejecute primero: python train.py")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

