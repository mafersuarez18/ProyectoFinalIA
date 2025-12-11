"""
Módulo de Ingesta de Datos
Migra información de archivos Excel a base de datos SQLite
"""

import pandas as pd
import os
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from tqdm import tqdm

Base = declarative_base()


class TextoClasico(Base):
    """Modelo de tabla para almacenar textos clásicos"""
    __tablename__ = 'textos_clasicos'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    texto = Column(Text, nullable=False)
    categoria = Column(String(50), nullable=False)
    fuente = Column(String(100))  # Archivo de origen


def crear_base_datos(db_path='database/textos_clasicos.db'):
    """Crea la base de datos y las tablas"""
    engine = create_engine(f'sqlite:///{db_path}', echo=False)
    Base.metadata.create_all(engine)
    return engine


def leer_archivos_excel(dataset_dir='Dataset'):
    """Lee todos los archivos Excel del directorio Dataset"""
    datos = []
    
    # Buscar todos los archivos .xlsx
    archivos = [f for f in os.listdir(dataset_dir) if f.endswith('.xlsx')]
    
    print(f"Encontrados {len(archivos)} archivos Excel")
    
    for archivo in tqdm(archivos, desc="Leyendo archivos"):
        try:
            file_path = os.path.join(dataset_dir, archivo)
            df = pd.read_excel(file_path)
            
            # Intentar identificar columnas de texto y categoría
            texto_col = None
            categoria_col = None
            
            # Categorías esperadas
            categorias_esperadas = ['areté', 'arete', 'poder', 'política', 'politica', 'dioses', 'dios', 'humanos']
            
            for col in df.columns:
                col_lower = str(col).lower()
                # Buscar columna de texto
                if 'texto' in col_lower or 'text' in col_lower or 'fragmento' in col_lower or 'contenido' in col_lower:
                    texto_col = col
                # Buscar columna de categoría
                if 'categoria' in col_lower or 'category' in col_lower or 'clase' in col_lower or 'label' in col_lower or 'etiqueta' in col_lower:
                    categoria_col = col
            
            # Si no se encuentra texto_col, buscar la columna con textos más largos
            if texto_col is None:
                object_cols = df.select_dtypes(include=['object']).columns
                if len(object_cols) > 0:
                    # Calcular longitud promedio de cada columna
                    longitudes = {}
                    for col in object_cols:
                        try:
                            avg_len = df[col].astype(str).str.len().mean()
                            longitudes[col] = avg_len
                        except:
                            pass
                    if longitudes:
                        # La columna con mayor longitud promedio es probablemente el texto
                        texto_col = max(longitudes.items(), key=lambda x: x[1])[0]
                    else:
                        texto_col = object_cols[0]
            
            # Si no se encuentra categoria_col, buscar columna con valores que coincidan con categorías esperadas
            if categoria_col is None:
                for col in df.columns:
                    if df[col].dtype == 'object':
                        # Verificar si los valores contienen palabras clave de categorías
                        valores_str = df[col].astype(str).str.lower()
                        coincidencias = sum(1 for val in valores_str if any(cat in val for cat in categorias_esperadas))
                        # Si al menos el 30% de los valores coinciden, es probablemente la columna de categoría
                        if coincidencias > len(df) * 0.3 and df[col].nunique() <= 10:
                            categoria_col = col
                            break
            
            # Debug: mostrar qué columnas se detectaron
            if len(datos) == 0:  # Solo mostrar en el primer archivo
                print(f"\n  [DEBUG] Archivo: {archivo}")
                print(f"    Columna de texto detectada: '{texto_col}'")
                print(f"    Columna de categoría detectada: '{categoria_col}'")
            
            # Procesar cada fila
            for idx, row in df.iterrows():
                texto = str(row[texto_col]) if texto_col else str(row.iloc[0])
                categoria = str(row[categoria_col]).strip() if categoria_col and pd.notna(row[categoria_col]) else None
                
                # Validar que el texto no esté vacío y no sea NaN
                if pd.notna(texto) and texto != 'nan' and len(texto.strip()) > 10:
                    # Si no hay categoría, intentar inferirla de otras columnas
                    if not categoria or categoria == 'nan':
                        # Buscar en otras columnas que puedan tener la categoría
                        for col in df.columns:
                            if col != texto_col and df[col].dtype == 'object':
                                val = str(row[col]).strip() if pd.notna(row[col]) else ''
                                val_lower = val.lower()
                                # Buscar palabras clave de categorías
                                if any(keyword in val_lower for keyword in ['areté', 'arete', 'poder', 'política', 'politica', 'dios', 'dioses', 'humano']):
                                    if not any(invalid in val_lower for invalid in ['número', 'numero', 'canto', 'realizado por el estudiante']):
                                        categoria = val
                                        break
                    
                    # Si aún no hay categoría válida, intentar inferir desde el texto
                    if not categoria or categoria == 'nan':
                        texto_lower = texto.lower()
                        if any(keyword in texto_lower for keyword in ['areté', 'arete', 'virtud', 'excelencia']):
                            categoria = 'Areté'
                        elif any(keyword in texto_lower for keyword in ['poder', 'política', 'politica', 'rey', 'gobierno']):
                            categoria = 'Poder y Política'
                        elif any(keyword in texto_lower for keyword in ['dios', 'dioses', 'olímp', 'zeus', 'divino']):
                            categoria = 'Relación entre Humanos y Dioses'
                        else:
                            categoria = 'Sin categoría'
                    
                    # Validar que la categoría no sea un número o valor inválido
                    # También validar que no sea un texto muy largo (probablemente es el texto mismo, no la categoría)
                    if categoria and categoria != 'nan' and not categoria.replace('.', '').replace('-', '').isdigit():
                        # Filtrar categorías que son textos muy largos (probablemente son el texto, no la categoría)
                        if len(categoria) > 100:
                            # Es probablemente el texto, no la categoría - inferir desde el texto
                            texto_lower = texto.lower()
                            if any(keyword in texto_lower for keyword in ['areté', 'arete', 'virtud', 'excelencia']):
                                categoria = 'Areté'
                            elif any(keyword in texto_lower for keyword in ['poder', 'política', 'politica', 'rey', 'gobierno']):
                                categoria = 'Poder y Política'
                            elif any(keyword in texto_lower for keyword in ['dios', 'dioses', 'olímp', 'zeus', 'divino']):
                                categoria = 'Relación entre Humanos y Dioses'
                            else:
                                categoria = 'Sin categoría'
                        
                        # Filtrar categorías que claramente no son válidas
                        cat_lower = categoria.lower()
                        if not any(invalid in cat_lower for invalid in ['número', 'numero', 'canto', 'realizado por el estudiante']):
                            datos.append({
                                'texto': texto.strip(),
                                'categoria': categoria,
                                'fuente': archivo
                            })
                        elif len(datos) < 3:  # Debug: mostrar qué se está filtrando
                            print(f"  [DEBUG] Filtrando categoría inválida: '{categoria[:50]}...' (texto: {texto[:50]}...)")
                    else:
                        # Si la categoría es un número, intentar usar el texto sin categoría o inferir
                        if len(texto.strip()) > 20:  # Textos más largos pueden inferir categoría
                            texto_lower = texto.lower()
                            if any(keyword in texto_lower for keyword in ['areté', 'arete', 'virtud']):
                                categoria = 'Areté'
                            elif any(keyword in texto_lower for keyword in ['poder', 'política', 'rey']):
                                categoria = 'Poder y Política'
                            elif any(keyword in texto_lower for keyword in ['dios', 'dioses', 'zeus']):
                                categoria = 'Relación entre Humanos y Dioses'
                            else:
                                categoria = 'Sin categoría'
                            
                            datos.append({
                                'texto': texto.strip(),
                                'categoria': categoria,
                                'fuente': archivo
                            })
        except Exception as e:
            print(f"Error procesando {archivo}: {e}")
            continue
    
    return datos


def migrar_a_base_datos(datos, engine):
    """Migra los datos a la base de datos"""
    Session = sessionmaker(bind=engine)
    session = Session()
    
    try:
        # Limpiar tabla existente
        session.query(TextoClasico).delete()
        
        # Insertar nuevos datos
        for dato in tqdm(datos, desc="Insertando en base de datos"):
            registro = TextoClasico(
                texto=dato['texto'],
                categoria=dato['categoria'],
                fuente=dato['fuente']
            )
            session.add(registro)
        
        session.commit()
        print(f"\n✓ Migrados {len(datos)} registros a la base de datos")
        
        # Mostrar estadísticas
        categorias = session.query(TextoClasico.categoria).distinct().all()
        print(f"\nCategorías encontradas: {[c[0] for c in categorias]}")
        
        for cat in categorias:
            count = session.query(TextoClasico).filter_by(categoria=cat[0]).count()
            print(f"  - {cat[0]}: {count} textos")
            
    except Exception as e:
        session.rollback()
        print(f"Error en la migración: {e}")
        raise
    finally:
        session.close()


def main():
    """Función principal de ingesta"""
    print("="*60)
    print("INGESTA DE DATOS - Migración Excel → Base de Datos")
    print("="*60)
    
    # Crear directorio de base de datos si no existe
    os.makedirs('database', exist_ok=True)
    
    # Crear base de datos
    engine = crear_base_datos()
    
    # Leer archivos Excel
    datos = leer_archivos_excel()
    
    if not datos:
        print("⚠ No se encontraron datos para migrar")
        print("\nPosibles causas:")
        print("  - Los archivos Excel no tienen la estructura esperada")
        print("  - Los textos son muy cortos (< 10 caracteres)")
        print("  - No se detectaron columnas de texto o categoría")
        print("\nEjecute 'python diagnostico_datos.py' para ver la estructura de los archivos")
        return
    
    print(f"\n✓ Se encontraron {len(datos)} registros válidos para migrar")
    
    # Migrar a base de datos
    migrar_a_base_datos(datos, engine)
    
    print("\n✓ Ingesta completada exitosamente")


if __name__ == '__main__':
    main()

