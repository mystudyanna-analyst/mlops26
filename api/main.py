import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat


MODEL_PATH = Path("/artifacts/model.pkl")


class ListingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: FiniteFloat | None
    longitude: FiniteFloat | None
    accommodates: FiniteFloat | None
    bathrooms: FiniteFloat | None
    bedrooms: FiniteFloat | None
    beds: FiniteFloat | None
    minimum_nights: FiniteFloat | None
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as model_file:
        app.state.pipeline = pickle.load(model_file)
    yield


app = FastAPI(title="Прогноз цены объявления", lifespan=lifespan)


@app.post("/predict")
def predict(features: ListingFeatures, request: Request) -> dict[str, float]:
    row = {
        name: np.nan if value is None else value
        for name, value in features.model_dump().items()
    }
    frame = pd.DataFrame([row], dtype=object)
    prediction = request.app.state.pipeline.predict(frame)[0]
    return {"prediction": float(prediction)}
