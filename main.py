import os

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from supabase import create_client


load_dotenv()

model_name = "modele_satisfaction"
version = "v1.0.0"

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("SUPABASE_URL ou SUPABASE_KEY manquante dans le fichier .env")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
model = joblib.load("modele_satisfaction.joblib")

app = FastAPI()


class ContactBatchItem(BaseModel):
    contact_id: int
    sinistre_id: int
    client_id: int
    date_contact: str
    canal: str
    motif_contact: str
    temps_attente_sec: int = Field(..., ge=0)
    nb_transferts: int = Field(..., ge=0)
    duree_traitement_min: int = Field(..., ge=0)
    resolution_premier_contact: str
    escalade: str
    nb_contacts_precedents: int = Field(..., ge=0)
    date_ouverture: str
    type_sinistre: str
    statut_dossier: str
    montant_estime: float
    date_derniere_action: str
    date_naissance: str
    date_inscription: str
    segment_client: str
    region: str
    departement: str


class BatchInput(BaseModel):
    contacts: list[ContactBatchItem]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()

    date_columns = [
        "date_contact",
        "date_ouverture",
        "date_derniere_action",
        "date_naissance",
        "date_inscription",
    ]

    for col in date_columns:
        features[col] = pd.to_datetime(features[col], errors="coerce")

    features["age_client_ans"] = (
        (features["date_contact"] - features["date_naissance"]).dt.days / 365.25
    )
    features["anciennete_client_jours"] = (
        features["date_contact"] - features["date_inscription"]
    ).dt.days
    features["anciennete_sinistre_jours"] = (
        features["date_contact"] - features["date_ouverture"]
    ).dt.days
    features["jours_depuis_derniere_action"] = (
        features["date_contact"] - features["date_derniere_action"]
    ).dt.days

    features["contact_annee"] = features["date_contact"].dt.year
    features["contact_mois"] = features["date_contact"].dt.month
    features["contact_jour_semaine"] = features["date_contact"].dt.dayofweek
    features["contact_fin_semaine"] = features["contact_jour_semaine"].isin([5, 6]).map(
        {True: "oui", False: "non"}
    )

    features["sinistre_annee_ouverture"] = features["date_ouverture"].dt.year
    features["montant_par_contact_precedent"] = features["montant_estime"] / (
        features["nb_contacts_precedents"] + 1
    )

    return features.drop(
        columns=[
            "contact_id",
            "client_id",
            "sinistre_id",
            "date_contact",
            "date_ouverture",
            "date_derniere_action",
            "date_naissance",
            "date_inscription",
            "satisfaction_score",
        ],
        errors="ignore",
    )


def save_prediction(contact_id: int, prediction: int) -> None:
    response = (
        supabase.table("contacts")
        .update({"satisfaction_score": prediction})
        .eq("contact_id", contact_id)
        .execute()
    )

    if not response.data:
        raise HTTPException(
            status_code=500,
            detail=f"Echec de mise a jour pour contact_id={contact_id}"
        )


@app.get("/")
def model_info():
    return {
        "name": model_name,
        "version": version,
    }


@app.post("/predict/batch")
def predict_batch(batch: BatchInput):
    if not batch.contacts:
        raise HTTPException(status_code=400, detail="Aucun contact a predire")

    df = pd.DataFrame([contact.model_dump() for contact in batch.contacts])

    df["resolution_premier_contact"] = (
        df["resolution_premier_contact"].astype(str).str.lower().str.strip()
    )
    df["escalade"] = df["escalade"].astype(str).str.lower().str.strip()

    X = build_features(df)
    predictions = model.predict(X)

    results = []

    for contact, prediction in zip(batch.contacts, predictions):
        prediction = int(prediction)

        if prediction not in [1, 2, 3, 4, 5]:
            raise HTTPException(status_code=500, detail=f"Prediction invalide: {prediction}")

        save_prediction(contact.contact_id, prediction)

        results.append({
            "contact_id": contact.contact_id,
            "prediction": prediction,
        })

    return results
