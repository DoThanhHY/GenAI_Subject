"""
Generate report_pairs.json for DistilGPT-2 fine-tuning.
Creates 1000+ (stats → report) pairs.

Usage:
    python scripts/generate_report_pairs.py

Output:
    data/processed/report_pairs.json
"""

import json
import random
import os
from datetime import datetime, timedelta

random.seed(42)

PRODUCT_CATEGORIES = [
    "Dresses", "Tops", "Bottoms", "Jackets", "Sweaters",
    "Jeans", "Shorts", "Skirts", "Coats", "Activewear",
    "Swimwear", "Lingerie", "Accessories", "Shoes", "Suits"
]

ADJECTIVES_POS = [
    "excellent", "great", "strong", "impressive", "outstanding",
    "remarkable", "solid", "robust", "exceptional", "notable"
]

ADJECTIVES_NEG = [
    "concerning", "disappointing", "declining", "struggling",
    "poor", "weakening", "challenging", "sluggish", "soft", "mixed"
]

TEMPLATES = [
    # Full report style
    {
        "template": "This period generated ${revenue} in revenue, a {trend}% {direction} from last {period}. "
                    "{product} were the top sellers with {rating} average rating across {orders} orders. "
                    "Customer feedback was generally {sentiment}, with {pct_pos}% positive reviews. "
                    "Main concerns: {concerns}. Overall, {summary}.",
        "weight": 30
    },
    {
        "template": "Sales report for {period}: Total revenue reached ${revenue}, {direction} {trend}% vs previous {period}. "
                    "Top category was {product} ({product_sales}% of total). "
                    "Average customer rating: {rating}/5. "
                    "{pct_pos}% of reviews were positive, {pct_neg}% negative. "
                    "Key insight: {insight}",
        "weight": 25
    },
    {
        "template": "Here is the {period} summary: Revenue of ${revenue} ({direction} {trend}% YoY). "
                    "Our best performing category: {product}. "
                    "Customer satisfaction at {rating}/5 stars with {total_reviews} total reviews. "
                    "Positive sentiment: {pct_pos}%. Negative: {pct_neg}%. "
                    "{recommendation}",
        "weight": 20
    },
    # Short summary style
    {
        "template": "Revenue: ${revenue} ({direction} {trend}%). Top: {product}. "
                    "Rating: {rating}/5. Sentiment: {pct_pos}% positive, {pct_neg}% negative. "
                    "{concerns}",
        "weight": 15
    },
    # Action-oriented
    {
        "template": "Action required: {product} saw {direction} {trend}% with ${revenue} in revenue. "
                    "Rating dropped to {rating}. Only {pct_pos}% positive feedback. "
                    "Key issues: {concerns}. Recommend: {recommendation}",
        "weight": 10
    }
]

SUMMARY_TEMPLATES = [
    "sales are healthy and trending upward across most categories.",
    "performance is stable with room for improvement in select categories.",
    "the numbers show strong momentum heading into next period.",
    "while overall revenue grew, customer satisfaction needs attention in certain areas.",
    "the business continues its positive trajectory with consistent customer satisfaction.",
    "focus should be on addressing quality concerns while maintaining revenue growth.",
    "seasonal trends positively impacted revenue this period.",
    "competitive pricing strategy is driving volume growth."
]

CONCERNS_LIST = [
    "fit and sizing inconsistencies in tops category",
    "fabric quality concerns reported for select items",
    "delivery delays affecting customer satisfaction",
    "limited size range in popular categories",
    "color discrepancies between photos and actual products",
    "pricing concerns for premium items",
    "inventory shortages for high-demand products",
    "customer service response times need improvement",
    "return rate higher than industry average",
    "product descriptions lacking sufficient detail",
    "durability issues reported after multiple washes",
    "lack of sustainable/eco-friendly options"
]

RECOMMENDATIONS = [
    "expand size range in best-selling categories",
    "review supplier quality standards for fabric sourcing",
    "invest in better product photography",
    "optimize inventory allocation for top products",
    "enhance product descriptions with detailed measurements",
    "implement customer feedback loop for continuous improvement",
    "launch quality assurance program for top-selling items",
    "consider sustainable material alternatives to attract eco-conscious buyers"
]


def generate_stats():
    """Generate random but realistic sales stats."""
    revenue = round(random.uniform(0.1, 5.0), 1)  # in millions
    trend = round(random.uniform(-15, 30), 1)
    product = random.choice(PRODUCT_CATEGORIES)
    rating = round(random.uniform(2.5, 4.8), 1)
    orders = random.randint(200, 8000)
    product_sales = random.randint(15, 45)
    total_reviews = random.randint(50, 3000)
    pct_pos = random.randint(40, 95)
    pct_neu = random.randint(2, 30)
    pct_neg = max(1, 100 - pct_pos - random.randint(2, 30))
    period = random.choice(["month", "quarter", "season"])
    direction = "up" if trend >= 0 else "down"
    sentiment = "positive" if pct_pos > 70 else "mixed" if pct_pos > 50 else "negative"
    concern = random.choice(CONCERNS_LIST)
    insight = f"{product} {'drove' if trend >= 0 else 'dragged'} revenue {'growth' if trend >= 0 else 'decline'}"
    recommendation = random.choice(RECOMMENDATIONS)
    summary = random.choice(SUMMARY_TEMPLATES)

    return {
        "revenue": f"{revenue}M",
        "trend": abs(trend),
        "direction": direction,
        "product": product,
        "rating": rating,
        "orders": orders,
        "product_sales": product_sales,
        "total_reviews": total_reviews,
        "pct_pos": pct_pos,
        "pct_neu": pct_neu,
        "pct_neg": pct_neg,
        "period": period,
        "sentiment": sentiment,
        "concerns": concern,
        "insight": insight,
        "recommendation": recommendation,
        "summary": summary,
    }


def fill_template(template, stats):
    """Fill template with generated stats."""
    return template.format(**stats)


def generate_pairs(num_pairs=1200):
    """Generate num_pairs (stats → report) pairs."""
    pairs = []

    # Weighted template selection
    templates_weighted = []
    for t in TEMPLATES:
        templates_weighted.extend([t] * t["weight"])

    for i in range(num_pairs):
        stats = generate_stats()
        template = random.choice(templates_weighted)["template"]
        report = fill_template(template, stats)

        pair = {
            "stats": {
                "total_revenue": stats["revenue"],
                "top_product": stats["product"],
                "trend": f"{stats['direction']} {stats['trend']}%",
                "avg_rating": stats["rating"],
                "total_orders": stats["orders"],
                "positive_pct": stats["pct_pos"],
                "negative_pct": stats["pct_neg"],
                "concerns": stats["concerns"]
            },
            "report": report
        }
        pairs.append(pair)

    return pairs


def main():
    os.makedirs("data/processed", exist_ok=True)

    print("Generating report pairs...")
    pairs = generate_pairs(1200)

    output_path = "data/processed/report_pairs.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(pairs)} pairs")
    print(f"Saved to: {output_path}")

    # Show 3 samples
    print("\n=== Sample Pairs ===")
    for i, pair in enumerate(pairs[:3]):
        print(f"\n--- Pair {i+1} ---")
        print(f"Stats: {json.dumps(pair['stats'], indent=2)}")
        print(f"Report: {pair['report']}")


if __name__ == "__main__":
    main()
