"""
Script de diagnóstico para examinar la estructura de los archivos Excel
"""

import pandas as pd
import os

print("="*70)
print("DIAGNÓSTICO DE ESTRUCTURA DE ARCHIVOS EXCEL")
print("="*70)

dataset_dir = 'Dataset'
archivos = [f for f in os.listdir(dataset_dir) if f.endswith('.xlsx')]

for archivo in archivos:
    file_path = os.path.join(dataset_dir, archivo)
    print(f"\n{'='*70}")
    print(f"Archivo: {archivo}")
    print("="*70)
    
    try:
        df = pd.read_excel(file_path)
        print(f"\nDimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
        print(f"\nColumnas:")
        for i, col in enumerate(df.columns):
            print(f"  {i+1}. '{col}' (tipo: {df[col].dtype})")
        
        print(f"\nPrimeras 3 filas:")
        print(df.head(3).to_string())
        
        print(f"\nValores únicos por columna:")
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 10:
                print(f"\n  {col}:")
                for val in unique_vals[:10]:
                    print(f"    - {val}")
            else:
                print(f"\n  {col}: {len(unique_vals)} valores únicos (mostrando primeros 5)")
                for val in unique_vals[:5]:
                    print(f"    - {val}")
        
        # Intentar identificar columnas automáticamente
        print(f"\n{'='*70}")
        print("ANÁLISIS AUTOMÁTICO:")
        print("="*70)
        
        # Buscar columna de texto (más larga en promedio)
        object_cols = df.select_dtypes(include=['object']).columns
        if len(object_cols) > 0:
            longitudes = {}
            for col in object_cols:
                try:
                    avg_len = df[col].astype(str).str.len().mean()
                    longitudes[col] = avg_len
                except:
                    pass
            
            if longitudes:
                texto_col = max(longitudes.items(), key=lambda x: x[1])[0]
                print(f"\n✓ Columna de TEXTO detectada: '{texto_col}' (longitud promedio: {longitudes[texto_col]:.1f})")
                
                # Mostrar ejemplo
                ejemplo = df[texto_col].dropna().iloc[0] if len(df[texto_col].dropna()) > 0 else "N/A"
                print(f"  Ejemplo: {str(ejemplo)[:100]}...")
        
        # Buscar columna de categoría
        categorias_esperadas = ['areté', 'arete', 'poder', 'política', 'politica', 'dioses', 'dios', 'humanos']
        categoria_col = None
        
        for col in df.columns:
            if df[col].dtype == 'object':
                valores_str = df[col].astype(str).str.lower()
                coincidencias = sum(1 for val in valores_str if any(cat in val for cat in categorias_esperadas))
                if coincidencias > len(df) * 0.3 and df[col].nunique() <= 10:
                    categoria_col = col
                    break
        
        if categoria_col:
            print(f"\n✓ Columna de CATEGORÍA detectada: '{categoria_col}'")
            print(f"  Valores únicos:")
            for val in df[categoria_col].dropna().unique():
                print(f"    - {val}")
        else:
            print(f"\n⚠ No se detectó columna de categoría automáticamente")
            print(f"  Revisando todas las columnas con pocos valores únicos:")
            for col in df.columns:
                if df[col].dtype == 'object' and df[col].nunique() <= 10:
                    print(f"\n  '{col}' ({df[col].nunique()} valores únicos):")
                    for val in df[col].dropna().unique()[:5]:
                        print(f"    - {val}")
        
    except Exception as e:
        print(f"Error leyendo {archivo}: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*70)
print("DIAGNÓSTICO COMPLETADO")
print("="*70)

