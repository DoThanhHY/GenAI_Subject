import os
import json
from transformers import pipeline


class ReportGenerator:
    def __init__(self, model_path="./models/distilgpt2-report", device=-1):
        self.model_path = model_path
        self.device = device
        self.generator = None

        if os.path.exists(model_path):
            self._load_model()
        else:
            print(f"Model not found at {model_path}")
            print("Using template-based fallback.")

    def _load_model(self):
        self.generator = pipeline(
            "text-generation",
            model=self.model_path,
            tokenizer=self.model_path,
            device=self.device,
        )

    def generate(self, stats_dict, max_length=150):
        prompt = self._build_prompt(stats_dict)

        if self.generator:
            result = self.generator(
                prompt,
                max_length=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=50256,
            )
            text = result[0]["generated_text"]
            # Extract only the Report: part
            if "Report:" in text:
                report = text.split("Report:")[-1].strip()
            else:
                report = text.replace(prompt, "").strip()
            return report
        else:
            return self._template_fallback(stats_dict)

    def _build_prompt(self, stats):
        stats_str = (
            f"total_revenue ${stats.get('total_revenue', 'N/A')}, "
            f"top_product {stats.get('top_product', 'N/A')}, "
            f"trend {stats.get('trend', 'N/A')}, "
            f"avg_rating {stats.get('avg_rating', 'N/A')}, "
            f"total_orders {stats.get('total_orders', 'N/A')}, "
            f"positive_pct {stats.get('positive_pct', 'N/A')}%, "
            f"negative_pct {stats.get('negative_pct', 'N/A')}%"
        )
        return f"Stats: {stats_str}\nReport:"

    def _template_fallback(self, stats):
        revenue = stats.get("total_revenue", "N/A")
        product = stats.get("top_product", "N/A")
        trend = stats.get("trend", "N/A")
        rating = stats.get("avg_rating", "N/A")
        orders = stats.get("total_orders", "N/A")
        pos = stats.get("positive_pct", "N/A")
        neg = stats.get("negative_pct", "N/A")
        concerns = stats.get("concerns", "N/A")

        return (
            f"This period generated ${revenue} in revenue with a trend of {trend}. "
            f"Top product category was {product} with an average rating of {rating} "
            f"across {orders} orders. Customer feedback shows {pos}% positive "
            f"and {neg}% negative reviews. "
            f"Areas for improvement: {concerns}."
        )


if __name__ == "__main__":
    rg = ReportGenerator()
    stats = {
        "total_revenue": "1.2M",
        "top_product": "Dresses",
        "trend": "up 15%",
        "avg_rating": 4.2,
        "total_orders": 3450,
        "positive_pct": 82,
        "negative_pct": 6,
        "concerns": "sizing inconsistencies reported",
    }
    print(rg.generate(stats))
