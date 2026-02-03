import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import COLUMNS_TO_DROP, TEST_SIZE, RANDOM_STATE, TARGET_COLUMN


def load_data(filepath):
    return pd.read_csv(filepath)


def analyze_correlations(df):
    return []


def remove_redundant_columns(df):
    print("[1a] Eliminando columnas redundantes y Data Leakage...")
    df_clean = df.drop(columns=COLUMNS_TO_DROP, errors='ignore')
    print(f"     Columnas eliminadas: {len(COLUMNS_TO_DROP)} (RED + gameId)")
    return df_clean


def split_features_target(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def split_train_test(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    print("[1b] Separando Train/Test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"     Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    ¿POR QUÉ SVM NECESITA ESCALADO Y LOS ÁRBOLES DE DECISIÓN NO?
    
    SVM (Support Vector Machines):
    - Los SVM calculan DISTANCIAS EUCLIDIANAS entre puntos de datos
    - Si una variable tiene rango [15000-20000] (ej: gold) y otra [0-15] (ej: kills),
      la variable con mayor rango dominará completamente el cálculo de distancias
    - Esto sesga el modelo hacia las variables de mayor escala
    - StandardScaler normaliza todas las variables a media=0 y desviación estándar=1
    - Así todas las variables contribuyen equitativamente a la decisión del modelo
    
    Árboles de Decisión:
    - Los árboles funcionan con DIVISIONES (splits) en los valores: "si gold > 17000"
    - Un split en un valor grande (gold > 17000) es tan válido como uno pequeño (kills > 5)
    - La ESCALA no afecta la calidad de las divisiones, solo importan los valores relativos
    - Por eso los árboles NO requieren escalado de características
    """
    print("[1b] Aplicando StandardScaler (obligatorio para SVM)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("     StandardScaler aplicado (media=0, std=1)")
    
    return X_train_scaled, X_test_scaled, scaler


def preprocess_data(filepath, show_correlation_analysis=True):
    df = load_data(filepath)
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    
    if show_correlation_analysis:
        analyze_correlations(df)
    
    df_clean = remove_redundant_columns(df)
    
    X, y = split_features_target(df_clean, TARGET_COLUMN)
    print(f"Features finales: {X.shape[1]} columnas")
    
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    feature_names = X.columns.tolist()
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names
