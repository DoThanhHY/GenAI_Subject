import os
from transformers import pipeline


class SentimentAnalyzer:
    def __init__(self, model_path="./models/distilbert-sentiment", device=-1):
        self.model_path = model_path
        self.device = device
        self.pipe = None

        if os.path.exists(model_path):
            self._load_model()
        else:
            print(f"Model not found at {model_path}")
            print("Please train the model first or download from Colab.")
            print("Using placeholder mode.")

    def _load_model(self):
        self.pipe = pipeline(
            "text-classification",
            model=self.model_path,
            tokenizer=self.model_path,
            device=self.device,
        )

    def predict(self, texts):
        if self.pipe is None:
            return self._placeholder_predict(texts)

        if isinstance(texts, str):
            texts = [texts]

        results = self.pipe(texts, truncation=True, padding=True, max_length=256)
        return [
            {
                "label": r["label"],
                "score": round(r["score"], 4),
            }
            for r in results
        ]

    def predict_batch(self, texts, batch_size=32):
        if self.pipe is None:
            return self._placeholder_predict(texts)

        all_results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            results = self.pipe(batch, truncation=True, padding=True, max_length=256)
            all_results.extend(results)
        return [
            {
                "label": r["label"],
                "score": round(r["score"], 4),
            }
            for r in all_results
        ]

    def _placeholder_predict(self, texts):
        import random
        labels = ["POSITIVE", "NEUTRAL", "NEGATIVE"]
        if isinstance(texts, str):
            texts = [texts]
        return [
            {"label": random.choice(labels), "score": round(random.uniform(0.5, 0.99), 4)}
            for _ in texts
        ]


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    test = [
        "I love this dress, it's perfect!",
        "Terrible quality, very disappointed.",
    ]
    for text, result in zip(test, analyzer.predict(test)):
        print(f"[{result['label']} ({result['score']:.2f})] {text}")
