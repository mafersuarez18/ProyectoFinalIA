"""
Módulo de Preprocesamiento y Balanceo de Clases
Aplica técnicas de NLP y asegura balanceo estadístico entre categorías
"""

import re
import string
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from collections import Counter


def limpiar_texto(texto):
    """
    Limpia y normaliza el texto para procesamiento NLP
    """
    if not isinstance(texto, str):
        texto = str(texto)
    
    # Convertir a minúsculas
    texto = texto.lower()
    
    # Eliminar caracteres especiales pero mantener acentos y puntuación básica
    texto = re.sub(r'[^\w\sáéíóúñü.,;:!?¿¡]', ' ', texto)
    
    # Normalizar espacios múltiples
    texto = re.sub(r'\s+', ' ', texto)
    
    # Eliminar espacios al inicio y final
    texto = texto.strip()
    
    return texto


def normalizar_categorias(categoria):
    """
    Normaliza los nombres de categorías a los estándares del proyecto
    """
    cat_lower = str(categoria).lower().strip()
    
    # Remover palabras comunes que pueden aparecer antes de la categoría
    cat_lower = re.sub(r'^(etiqueta|label|categoria|category|clase|tipo)\s*:?\s*', '', cat_lower)
    cat_lower = cat_lower.strip()
    
    # Mapeo de variaciones posibles (ordenado por especificidad)
    mapeo_especifico = {
        'relación entre humanos y dioses': 'Relación entre Humanos y Dioses',
        'relacion entre humanos y dioses': 'Relación entre Humanos y Dioses',
        'humanos y dioses': 'Relación entre Humanos y Dioses',
        'poder y política': 'Poder y Política',
        'poder y politica': 'Poder y Política',
    }
    
    # Buscar coincidencias específicas primero
    for key, value in mapeo_especifico.items():
        if key in cat_lower:
            return value
    
    # Mapeo de palabras clave individuales
    if 'areté' in cat_lower or 'arete' in cat_lower:
        return 'Areté'
    elif 'poder' in cat_lower or 'política' in cat_lower or 'politica' in cat_lower:
        return 'Poder y Política'
    elif 'dios' in cat_lower or 'dioses' in cat_lower or 'humano' in cat_lower:
        return 'Relación entre Humanos y Dioses'
    
    # Si no hay coincidencia, capitalizar primera letra
    return categoria.capitalize() if categoria else 'Sin categoría'


def cargar_datos_desde_db(db_path='database/textos_clasicos.db'):
    """
    Carga datos desde la base de datos SQLite
    """
    import sys
    import os
    # Importar desde el mismo paquete
    from data_ingestion import TextoClasico
    
    engine = create_engine(f'sqlite:///{db_path}')
    Session = sessionmaker(bind=engine)
    session = Session()
    
    try:
        registros = session.query(TextoClasico).all()
        datos = []
        
        for reg in registros:
            datos.append({
                'texto': reg.texto,
                'categoria': reg.categoria
            })
        
        return pd.DataFrame(datos)
    finally:
        session.close()


def balancear_clases(df, estrategia='smote', random_state=42):
    """
    Balancea las clases del dataset
    
    Estrategias disponibles:
    - 'oversample': Sobremuestreo aleatorio (por defecto)
    - 'undersample': Submuestreo aleatorio
    - 'smote_tomek': Sobremuestreo + limpieza (simplificado)
    - 'none': Sin balanceo
    """
    print("\n" + "="*60)
    print("BALANCEO DE CLASES")
    print("="*60)
    
    # Mostrar distribución original
    print("\nDistribución original:")
    distribucion = df['categoria'].value_counts()
    print(distribucion)
    
    # Convertir texto a características numéricas (usando longitud y otras features simples)
    # Para SMOTE necesitamos características numéricas
    # En el entrenamiento real usaremos embeddings, aquí solo para balanceo básico
    
    if estrategia == 'none':
        print("\n✓ Sin balanceo aplicado")
        return df
    
    # Para balanceo real, necesitamos usar embeddings o características
    # Por ahora, aplicaremos balanceo basado en muestreo aleatorio
    # que es más apropiado para datos de texto
    
    min_count = distribucion.min()
    max_count = distribucion.max()
    
    print(f"\nClase minoritaria: {min_count} muestras")
    print(f"Clase mayoritaria: {max_count} muestras")
    print(f"Ratio de desbalance: {max_count/min_count:.2f}:1")
    
    if estrategia == 'undersample':
        # Submuestreo: tomar muestras aleatorias hasta igualar la clase minoritaria
        grupos = []
        for categoria, grupo in df.groupby('categoria'):
            muestras = grupo.sample(min(len(grupo), min_count), random_state=random_state)
            grupos.append(muestras)
        df_balanced = pd.concat(grupos, ignore_index=True)
        
        print(f"\n✓ Submuestreo aplicado: {len(df_balanced)} muestras")
        
    elif estrategia == 'oversample':
        # Sobremuestreo: replicar muestras de clases minoritarias
        grupos = []
        for categoria, grupo in df.groupby('categoria'):
            muestras = grupo.sample(max_count, replace=True, random_state=random_state)
            grupos.append(muestras)
        df_balanced = pd.concat(grupos, ignore_index=True)
        
        print(f"\n✓ Sobremuestreo aplicado: {len(df_balanced)} muestras")
        
    elif estrategia == 'smote_tomek':
        # Estrategia híbrida: primero sobremuestreo, luego limpieza
        # Para texto, usamos una versión simplificada
        df_balanced = df.copy()
        
        # Aplicar sobremuestreo aleatorio a clases minoritarias
        for categoria in distribucion.index:
            count = distribucion[categoria]
            if count < max_count:
                # Replicar muestras aleatorias
                muestras_adicionales = max_count - count
                muestras = df[df['categoria'] == categoria].sample(
                    muestras_adicionales, replace=True, random_state=random_state
                )
                df_balanced = pd.concat([df_balanced, muestras], ignore_index=True)
        
        print(f"\n✓ SMOTE-Tomek (simplificado) aplicado: {len(df_balanced)} muestras")
    else:
        # Por defecto, sobremuestreo
        df_balanced = df.copy()
        for categoria in distribucion.index:
            count = distribucion[categoria]
            if count < max_count:
                muestras_adicionales = max_count - count
                muestras = df[df['categoria'] == categoria].sample(
                    muestras_adicionales, replace=True, random_state=random_state
                )
                df_balanced = pd.concat([df_balanced, muestras], ignore_index=True)
        
        print(f"\n✓ Sobremuestreo aplicado: {len(df_balanced)} muestras")
    
    # Mostrar distribución final
    print("\nDistribución después del balanceo:")
    print(df_balanced['categoria'].value_counts())
    
    return df_balanced


def preprocesar_datos(db_path='database/textos_clasicos.db', 
                     estrategia_balanceo='oversample',
                     test_size=0.2,
                     val_size=0.1,
                     random_state=42):
    """
    Pipeline completo de preprocesamiento
    
    Returns:
        train_df, val_df, test_df: DataFrames preprocesados
    """
    print("="*60)
    print("PREPROCESAMIENTO DE DATOS")
    print("="*60)
    
    # Cargar datos desde base de datos
    print("\n1. Cargando datos desde base de datos...")
    df = cargar_datos_desde_db(db_path)
    print(f"   ✓ Cargados {len(df)} registros")
    
    # Limpiar textos
    print("\n2. Limpiando y normalizando textos...")
    df['texto_limpio'] = df['texto'].apply(limpiar_texto)
    
    # Normalizar categorías
    print("\n3. Normalizando categorías...")
    df['categoria'] = df['categoria'].apply(normalizar_categorias)
    
    # Filtrar textos muy cortos o inválidos
    df = df[df['texto_limpio'].str.len() > 20]
    print(f"   ✓ {len(df)} registros válidos después de filtrado")
    
    # Verificar categorías
    categorias_unicas = df['categoria'].unique()
    categorias_requeridas = ['Areté', 'Poder y Política', 'Relación entre Humanos y Dioses']
    
    print(f"\n4. Categorías encontradas después de normalización: {list(categorias_unicas)}")
    
    # Contar cuántas categorías requeridas tenemos
    categorias_encontradas = [cat for cat in categorias_unicas if cat in categorias_requeridas]
    print(f"   Categorías requeridas encontradas: {len(categorias_encontradas)}/{len(categorias_requeridas)}")
    
    # Si no tenemos ninguna categoría requerida, intentar inferir desde el texto
    if len(categorias_encontradas) == 0:
        print("\n   ⚠ No se encontraron categorías requeridas. Intentando inferir desde el texto...")
        def inferir_categoria(texto):
            texto_lower = str(texto).lower()
            if any(keyword in texto_lower for keyword in ['areté', 'arete', 'virtud', 'excelencia', 'virtuoso']):
                return 'Areté'
            elif any(keyword in texto_lower for keyword in ['poder', 'política', 'politica', 'rey', 'gobierno', 'estado', 'autoridad']):
                return 'Poder y Política'
            elif any(keyword in texto_lower for keyword in ['dios', 'dioses', 'olímp', 'zeus', 'atenea', 'apolo', 'divino', 'sagrado', 'templo']):
                return 'Relación entre Humanos y Dioses'
            return None
        
        # Aplicar inferencia
        categorias_inferidas = df['texto_limpio'].apply(inferir_categoria)
        df_inferidos = df[categorias_inferidas.notna()].copy()
        df_inferidos['categoria'] = categorias_inferidas[df_inferidos.index]
        
        if len(df_inferidos) > 0:
            print(f"   ✓ Se inferieron {len(df_inferidos)} categorías desde el texto")
            df = df_inferidos
        else:
            print("   ⚠ No se pudieron inferir categorías. Usando todas las categorías disponibles.")
            # No filtrar, usar todas las categorías disponibles
    else:
        # Filtrar solo las categorías requeridas que tenemos
        df = df[df['categoria'].isin(categorias_requeridas)]
    
    if len(df) == 0:
        print("\n⚠ ADVERTENCIA: No se encontraron datos con las categorías requeridas")
        print("   El dataset puede estar vacío o las categorías no se detectaron correctamente.")
        print("   Revisando datos disponibles en la base de datos...")
        
        # Cargar datos sin filtrar para mostrar qué hay
        df_all = cargar_datos_desde_db(db_path)
        if len(df_all) > 0:
            print(f"\n   Datos disponibles en BD: {len(df_all)} registros")
            print(f"   Categorías en BD: {df_all['categoria'].unique()}")
            print("\n   Sugerencia: Revise la estructura de los archivos Excel y ajuste la detección de columnas.")
        
        raise ValueError("No se encontraron datos válidos para entrenar. Revise la estructura de los archivos Excel.")
    
    # Balancear clases
    print("\n5. Balanceando clases...")
    df_balanced = balancear_clases(df, estrategia=estrategia_balanceo, random_state=random_state)
    
    # Dividir en train/val/test
    print("\n6. Dividiendo en conjuntos de entrenamiento, validación y prueba...")
    
    # Primero separar train+val de test
    train_val_df, test_df = train_test_split(
        df_balanced,
        test_size=test_size,
        stratify=df_balanced['categoria'],
        random_state=random_state
    )
    
    # Luego separar train de val
    val_ratio = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        stratify=train_val_df['categoria'],
        random_state=random_state
    )
    
    print(f"   ✓ Conjunto de entrenamiento: {len(train_df)} muestras")
    print(f"   ✓ Conjunto de validación: {len(val_df)} muestras")
    print(f"   ✓ Conjunto de prueba: {len(test_df)} muestras")
    
    # Guardar datos preprocesados
    print("\n7. Guardando datos preprocesados...")
    os.makedirs('database', exist_ok=True)
    train_df.to_csv('database/train.csv', index=False)
    val_df.to_csv('database/val.csv', index=False)
    test_df.to_csv('database/test.csv', index=False)
    print("   ✓ Datos guardados en database/")
    
    return train_df, val_df, test_df


def main():
    """Función principal de preprocesamiento"""
    import os
    
    # Verificar que existe la base de datos
    if not os.path.exists('database/textos_clasicos.db'):
        print("⚠ Error: No se encuentra la base de datos.")
        print("   Ejecute primero: python src/data_ingestion.py")
        return
    
    # Ejecutar preprocesamiento
    train_df, val_df, test_df = preprocesar_datos(
        estrategia_balanceo='oversample',  # Cambiar según necesidad
        random_state=42
    )
    
    print("\n" + "="*60)
    print("✓ PREPROCESAMIENTO COMPLETADO")
    print("="*60)


if __name__ == '__main__':
    import os
    import sys
    # Añadir el directorio raíz y src al path
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(root_dir, 'src')
    sys.path.insert(0, root_dir)
    sys.path.insert(0, src_dir)
    main()

