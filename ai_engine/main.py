from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client, Client
from dotenv import load_dotenv
import os
import pickle

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)

# Inicializamos la API
app = FastAPI(title="Backend de Estate Atenti")

# Configuración de CORS para permitir conexiones desde la interfaz web
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite peticiones desde cualquier origen en desarrollo
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos los métodos HTTP (POST, GET, etc.)
    allow_headers=["*"],
)

# Cargamos el modelo y el vectorizador
with open('modelo_phishing.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizador.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

@app.get("/")
def home():
    return {"mensaje": "API del motor de IA de Estate Atenti en línea y operativa. No te olvides de agregar /docs en la URLpara ver la documentación interactiva."}

# Estructura de los datos que recibiremos
class EmailInput(BaseModel):
    text: str

@app.post("/predict")
def predict_email(email: EmailInput):
    if not email.text.strip():
        return {"probabilidad": 0.0, "es_phishing": False}
        
    # Transformar texto a números
    text_tfidf = vectorizer.transform([email.text])
    
    # Predecir probabilidad
    probabilities = model.predict_proba(text_tfidf)[0]
    phishing_prob = probabilities[1]

    #conexion con base de datos
    try:
        supabase.table("historial").insert({
            "contenido": email.text,
            "probabilidad": float(phishing_prob)
        }).execute()
    except Exception as e:
        print(f"Error guardando en Supabase: {e}")
    
    return {
        "probabilidad": round(float(phishing_prob), 4),
        "es_phishing": bool(phishing_prob > 0.5)
    }

@app.get("/historial")
def obtener_historial():
    response = (
        supabase.table("historial") 
        .select("*") 
        .order("fecha", desc=True) 
        .execute()
    )
    return response.data
