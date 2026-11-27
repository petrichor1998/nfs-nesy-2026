"""Client for the hosted FOLD-SE-M multicategory API."""

import json
import math
import os
from urllib.parse import urlsplit

import pandas as pd
import requests


HTTP_API_URL = "http://ec2-52-0-60-249.compute-1.amazonaws.com"
HTTP_API_URLS = {
    HTTP_API_URL,
    "http://foldse-loadbalancer-339280618.us-east-1.elb.amazonaws.com",
}


class FoldsemError(RuntimeError):
    pass


class FoldsemClient:
    def __init__(self):
        base_url = os.environ.get("FOLDSEM_API_URL", "").rstrip("/")
        url = urlsplit(base_url)
        if base_url in HTTP_API_URLS and os.environ.get("FOLDSEM_ALLOW_HTTP") != "1":
            raise FoldsemError("The legacy FOLD-SE-M endpoint requires FOLDSEM_ALLOW_HTTP=1.")
        if (
            (url.scheme != "https" and base_url not in HTTP_API_URLS)
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise FoldsemError("Set FOLDSEM_API_URL to the provider's HTTPS base URL.")
        self.base_url = base_url
        self.credentials = {
            "username": os.environ.get("FOLDSEM_USERNAME", ""),
            "password": os.environ.get("FOLDSEM_PASSWORD", ""),
        }
        if not all(self.credentials.values()):
            raise FoldsemError("Set FOLDSEM_USERNAME and FOLDSEM_PASSWORD.")

    def post(self, method, payload):
        try:
            response = requests.post(
                f"{self.base_url}/auth/{method}/",
                json={**self.credentials, **payload},
                timeout=(15, 600),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise FoldsemError("Could not reach the FOLD-SE-M API or the request timed out.") from None
        if not 200 <= response.status_code < 300:
            raise FoldsemError(f"FOLD-SE-M {method} returned HTTP {response.status_code}.")
        try:
            return response.json()
        except ValueError:
            raise FoldsemError(f"FOLD-SE-M {method} did not return JSON.") from None

    def learn_and_evaluate(self, tables, ratio, tail):
        frames = {split: pd.read_csv(path).add_prefix("str_") for split, path in tables.items()}
        names = frames["train"].columns.tolist()
        if len(names) < 2 or any(frame.columns.tolist() != names for frame in frames.values()):
            raise FoldsemError("Filter tables must share the same feature and label columns.")
        encoded = {split: frame.to_json(orient="split") for split, frame in frames.items()}
        learned = checked_result(self.post("foldmodel_multicategory", {
            "data_frame_json": encoded["train"],
            "test_data_frame_json": "",
            "numattrs": "",
            "strattrs": ",".join(names[:-1]),
            "label_value": names[-1],
            "hyp1": "",
            "hyp2": str(ratio),
            "hyp3": str(tail),
            "positive_value": "",
            "save_model": "local",
        }), "training")

        rules = learned.get("rules")
        model = learned.get("model_json")
        if not isinstance(rules, str) or not model:
            raise FoldsemError("FOLD-SE-M did not return rules and a model.")
        model_json = model if isinstance(model, str) else json.dumps(model)
        try:
            stats = {key: int(learned[key]) for key in ("n_rules", "n_preds", "size")}
        except (KeyError, TypeError, ValueError, OverflowError):
            raise FoldsemError("FOLD-SE-M returned invalid rule counts.") from None

        splits = ("train", "val", "test")
        tested = self.evaluate(model_json, [encoded[split] for split in splits])
        accuracies = {}
        for split, result in zip(splits, tested):
            try:
                accuracy = float(result["accuracy"])
            except (KeyError, TypeError, ValueError):
                raise FoldsemError(f"FOLD-SE-M returned invalid accuracy for {split}.") from None
            if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
                raise FoldsemError(f"FOLD-SE-M returned invalid accuracy for {split}.")
            accuracies[split] = accuracy

        return rules, model_json, stats, accuracies

    def evaluate(self, model_json, datasets):
        tested = self.post("foldmodel_multicategory_json", {
            "test_data_frame_json_list": datasets,
            "json_model": model_json,
        })
        if not isinstance(tested, list) or len(tested) != len(datasets):
            raise FoldsemError("FOLD-SE-M returned an unexpected number of evaluation results.")
        return [checked_result(result, "evaluation") for result in tested]

    def predict(self, model_json, features):
        columns = [f"str_{index}" for index in range(len(features) + 1)]
        # The last column names the target expected by the saved model.
        frame = pd.DataFrame([[*features, None]], columns=columns)
        result, = self.evaluate(model_json, [frame.to_json(orient="split")])
        predictions = result.get("test_results")
        if not isinstance(predictions, list) or len(predictions) != 1:
            raise FoldsemError("FOLD-SE-M did not return one per-row prediction.")
        return predictions[0]


def checked_result(response, stage):
    if not isinstance(response, dict) or "error" not in response:
        raise FoldsemError(f"FOLD-SE-M returned an unexpected response during {stage}.")
    if response["error"] is not None:
        raise FoldsemError(f"FOLD-SE-M rejected {stage}. Check account access and API limits.")
    return response
