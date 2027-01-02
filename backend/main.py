from urllib.parse import urlparse

from fastapi import FastAPI
from pydantic import BaseModel

from backend.feature_extraction.domain_features import extract_domain_features
from backend.feature_extraction.ssl_features import extract_ssl_features
from backend.model.predictor import build_feature_vector, predict


app = FastAPI(
    title="AI Phishing Detection API",
    version="2.0.0"
)


class WebsiteData(BaseModel):
    url: str
    title: str = ""
    url_features: dict = {}
    html_features: dict = {}


@app.get("/")
def root():
    return {
        "message": "AI Phishing Detection API is running",
        "model": "registrable-domain feature set (20 features, 6 models, majority vote)"
    }


@app.post("/analyze")
def analyze_website(data: WebsiteData):

    # Domain evidence is collected on the registrable domain, so www. and the
    # bare host produce the same values.
    domain_features = extract_domain_features(data.url)

    # The certificate is collected for the user, not for the model: adding it
    # as a feature moved nothing in the evaluation.
    ssl_features = extract_ssl_features(data.url)

    url_evidence = {
        "https_enabled": 1.0 if (urlparse(data.url).scheme or "").lower() == "https" else 0.0
    }

    feature_vector = build_feature_vector(
        data.html_features,
        domain_features,
        url_evidence,
    )

    prediction = predict(feature_vector, host=domain_features.get("domain_name") or "")

    return {
        "status": "success",

        "url": data.url,
        "title": data.title,

        "url_features": data.url_features,
        "html_features": data.html_features,

        "domain_features": domain_features,
        "ssl_features": ssl_features,

        "prediction": prediction
    }
