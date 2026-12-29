from fastapi import FastAPI
from pydantic import BaseModel

from backend.feature_extraction.domain_features import extract_domain_features
from backend.feature_extraction.ssl_features import extract_ssl_features
from backend.feature_extraction.url_features import extract_url_features
from backend.model.predictor import build_feature_vector, predict


app = FastAPI(
    title="AI Phishing Detection API",
    version="1.1.0"
)


class WebsiteData(BaseModel):
    url: str
    title: str = ""
    url_features: dict = {}
    html_features: dict = {}


@app.get("/")
def root():
    return {
        "message": "AI Phishing Detection API is running"
    }


@app.post("/analyze")
def analyze_website(data: WebsiteData):

    domain_features = extract_domain_features(data.url)
    ssl_features = extract_ssl_features(data.url)

    # URL features for the model are recomputed here so they match the
    # training notebook exactly (the extension's values are for display).
    model_url_features = extract_url_features(data.url)

    feature_vector = build_feature_vector(
        model_url_features,
        data.html_features,
        domain_features,
        ssl_features,
    )

    prediction = predict(
        feature_vector,
        keywords=model_url_features.get("suspicious_keywords", []),
    )

    return {
        "status": "success",

        "url": data.url,
        "title": data.title,

        "url_features": data.url_features,
        "html_features": data.html_features,

        # The URL features the models were actually served, recomputed here.
        "model_url_features": model_url_features,

        "domain_features": domain_features,
        "ssl_features": ssl_features,

        "prediction": prediction
    }
