import pandas as pd
import joblib
import re
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import RandomOverSampler

# Lista de palabras comunes en español para ignorar
stop_words_es = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para",
    "con", "no", "una", "su", "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o",
    "este", "sí", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también",
    "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos",
    "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto"
]

# Misma función de limpieza
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize('NFD', texto).encode('ascii', 'ignore').decode('utf-8')
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Cargar datos limpios
df = pd.read_csv("data/dataset_limpio.csv", encoding="latin-1")
df["etiqueta_num"] = df["etiqueta"].map({"legitimo": 0, "fraudulento": 1})

X = df["texto_limpio"]
y = df["etiqueta_num"]

# Equilibrar clases (tenemos más fraudulentos)
ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(X.to_numpy().reshape(-1,1), y)
X_res = X_res.ravel()

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# Vectorizar texto
vectorizador = TfidfVectorizer(ngram_range=(1,3), max_features=5000, stop_words=stop_words_es)
X_train_vec = vectorizador.fit_transform(X_train)

# Crear y entrenar modelo
from sklearn.linear_model import LogisticRegression
modelo = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
modelo.fit(X_train_vec, y_train)

# Evaluar rendimiento
y_pred = modelo.predict(vectorizador.transform(X_test))
print(f"\n📊 F1-score: {f1_score(y_test, y_pred):.2f}")
print("\n📋 Reporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["Legítimo", "Fraudulento"]))

# Guardar archivos entrenados
joblib.dump(modelo, "modelos/modelo_fraudes.pkl")
joblib.dump(vectorizador, "modelos/vectorizador.pkl")
print("\n✅ Modelo guardado correctamente en la carpeta 'modelos'")