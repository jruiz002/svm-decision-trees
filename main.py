from data_preprocessing import preprocess_data
from svm_models import compare_svm_kernels, analyze_separability
from decision_tree_models import train_decision_tree, evaluate_tree_model, visualize_tree, plot_feature_importance
from config import DATA_PATH, SVM_KERNELS


def print_final_report(results):
    linear_acc = results.get('linear', {}).get('accuracy', 0)
    rbf_acc = results.get('rbf', {}).get('accuracy', 0)
    diff = rbf_acc - linear_acc
    
    if abs(diff) < 0.02:
        sep_type = "MIXTA"
    elif diff > 0:
        sep_type = "NO LINEAL"
    else:
        sep_type = "LINEAL"
    
    print("\n" + "="*60)
    print("RESUMEN FINAL")
    print("="*60)
    print(f"Mejor modelo: SVM {'Linear' if linear_acc >= rbf_acc else 'RBF'}")
    print(f"Accuracy: {max(linear_acc, rbf_acc):.4f}")
    print(f"Separabilidad: {sep_type}")
    print("="*60 + "\n")


def main():
    print("\n" + "="*60)
    print("TASK 3 - SVM y Arboles de Decision")
    print("League of Legends - Diamond Ranked Games (10 min)")
    print("="*60)
    
    print("\n[PASO 1] LIMPIEZA Y PRE-PROCESAMIENTO")
    print("-" * 60)
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(DATA_PATH)
    
    print("\n[PASO 2] SUPPORT VECTOR MACHINES")
    print("-" * 60)
    kernels = list(SVM_KERNELS.values())
    results = compare_svm_kernels(X_train, X_test, y_train, y_test, kernels=kernels)
    
    analyze_separability(results)
    
    print("\n[PASO 3] ÁRBOLES DE DECISIÓN")
    print("-" * 60)
    # a. Entrene un DecisionTreeClassifier
    tree_model = train_decision_tree(X_train, y_train, max_depth=None)
    evaluate_tree_model(tree_model, X_test, y_test)
    
    # b. Visualización (max_depth=3)
    visualize_tree(tree_model, feature_names, max_depth_viz=3)
    
    # c. Feature Importance
    plot_feature_importance(tree_model, feature_names)
    
    print_final_report(results)
    
    return results


if __name__ == "__main__":
    results = main()
