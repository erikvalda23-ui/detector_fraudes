import pandas as pd
import re
import unicodedata

# Limpieza completa SIN spaCy
def limpiar_texto(texto):
    texto = str(texto).lower()
    # Quitar tildes
    texto = unicodedata.normalize('NFD', texto).encode('ascii', 'ignore').decode('utf-8')
    # Quitar símbolos y números innecesarios
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    # Quitar espacios extras
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Cargar datos
df = pd.read_csv("data/mensajes.csv", encoding="latin-1", sep=None, engine="python", on_bad_lines="skip")
df.columns = ["texto", "etiqueta"]
df = df.dropna()

# Aplicar limpieza
df["texto_limpio"] = df["texto"].apply(limpiar_texto)

# Guardar
df.to_csv("data/dataset_limpio.csv", index=False, encoding="utf-8")
print("✅ Datos listos:")
print(df["etiqueta"].value_counts())