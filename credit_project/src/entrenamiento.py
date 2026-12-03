import pandas as pd
import glob
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

def training():
    print("Cargando datos...")

    path = '/opt/airflow/data/t_customer_credit_default'
    csv_file = glob.glob(f"{path}/*.csv")

    if not csv_file:
        print("No se ha encontrado ningun archivo csv en la ruta, verifica su contenido")
        return
    
    df = pd.read_csv(csv_file[0])
    print("Datos cargados.")

    training_column = 'default_payment_next_month'

    X = df.drop(columns = [training_column, 'customer_id'])

    y = df[training_column]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train , y_test = train_test_split(X_scaled, y, test_size = 0.2, random_state = 42)

    print("Entrenando modelo, espere...")

    model = LogisticRegression(max_iter = 1000, class_weight = 'balanced')

    model.fit(X_train,y_train)

    print("Evaluando modelo...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:,1]

    print("\n --- Clasification Report ---")
    print(classification_report(y_test, predictions))

    print(f"ROC AUC score: {roc_auc_score(y_test, probabilities):.4f}")

    with open('/opt/airflow/data/credit_model.pkl', 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)

        print("Modelo guardado con éxito.")

if __name__ == '__main__':
    training()