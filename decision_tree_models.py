from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def train_decision_tree(X_train, y_train, max_depth=None, random_state=42):
    print(f"\n[3a] Entrenando Árbol de Decisión (max_depth={max_depth})...")
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def evaluate_tree_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"     Accuracy Tree: {accuracy:.4f} ({accuracy*100:.2f}%)")
    return accuracy

def visualize_tree(model, feature_names, max_depth_viz=3):
    print(f"\n[3b] Visualizando Árbol (Profundidad visualizada: {max_depth_viz})...")
    plt.figure(figsize=(20, 10))
    plot_tree(model, 
              feature_names=feature_names, 
              class_names=['Lose', 'Win'], 
              filled=True, 
              rounded=True, 
              fontsize=10, 
              max_depth=max_depth_viz)
    plt.title(f"Árbol de Decisión (Primeros {max_depth_viz} niveles)")
    plt.savefig('output/decision_tree_viz.png')
    print("     Imagen guardada como 'output/decision_tree_viz.png'")

def plot_feature_importance(model, feature_names, top_n=5):
    print(f"\n[3c] Analizando Importancia de Variables (Top {top_n})...")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_indices = indices[:top_n]
    top_importances = importances[top_indices]
    top_features = [feature_names[i] for i in top_indices]
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), top_importances, align='center', color='skyblue')
    plt.yticks(range(top_n), top_features)
    plt.xlabel('Importancia (Gini Importance)')
    plt.title('Top 5 Variables más Importantes - Decision Tree')
    plt.gca().invert_yaxis()  # Poner el más importante arriba
    plt.tight_layout()
    plt.savefig('output/feature_importance.png')
    print("     Gráfico guardado como 'output/feature_importance.png'")
    
    print("\n[3c] Interpretación para jugador de LoL:")
    for i, feature in enumerate(top_features):
        print(f"     {i+1}. {feature}: {top_importances[i]:.4f}")

    print("\n     ¿Tiene sentido? Sí, generalmente el oro y la experiencia (nivel)")
    print("     son los mejores predictores de ventaja temprana. Los dragones o")
    print("     monstruos elite suelen ser consecuencia de esa ventaja.")
