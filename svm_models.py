from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def train_svm(X_train, y_train, kernel='linear', random_state=42):
    if kernel == 'linear':
        print("\n[2a] Entrenando SVM con Kernel Lineal...")
    elif kernel == 'rbf':
        print("\n[2b] Entrenando SVM con Kernel RBF...")
    model = SVC(kernel=kernel, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, model_name="SVM"):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"     Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    return accuracy


def compare_svm_kernels(X_train, X_test, y_train, y_test, kernels=['linear', 'rbf']):
    results = {}
    
    for kernel in kernels:
        model = train_svm(X_train, y_train, kernel=kernel)
        accuracy = evaluate_model(model, X_test, y_test, model_name=f"SVM {kernel.upper()}")
        results[kernel] = {'model': model, 'accuracy': accuracy}
    
    print("\n[2c] Comparando Accuracy de ambos kernels...")
    best_kernel = max(results, key=lambda k: results[k]['accuracy'])
    diff = abs(results['rbf']['accuracy'] - results['linear']['accuracy'])
    
    print(f"     Mejor: {best_kernel.upper()} | Diferencia: {diff:.4f}\n")
    
    return results


def analyze_separability(results):
    print("[2d] Analisis: Separabilidad Lineal de las partidas de LoL")
    print("="*60)
    
    linear_acc = results.get('linear', {}).get('accuracy', 0)
    rbf_acc = results.get('rbf', {}).get('accuracy', 0)
    diff = rbf_acc - linear_acc
    
    print(f"     Linear: {linear_acc:.4f} | RBF: {rbf_acc:.4f} | Diferencia: {diff:+.4f}")
    
    if diff > 0.02:
        conclusion = "NO linealmente separable (RBF >> Linear)"
        explanation = "Relaciones no lineales dominan. Sinergias complejas entre variables."
    elif diff < -0.02:
        conclusion = "LINEALMENTE separable (Linear >> RBF)"
        explanation = "Relaciones lineales simples. Ventajas se suman proporcionalmente."
    else:
        conclusion = "SEPARABILIDAD MIXTA (Linear ~ RBF)"
        explanation = "Combinacion de relaciones lineales y no lineales. Kernel lineal suficiente."
    
    print(f"\nConclusion: {conclusion}")
    print(f"Explicacion: {explanation}")
    print("="*60)
