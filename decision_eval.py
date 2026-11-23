import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import KEV_URL, KevClient

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "decision_eval"


def predict(client: KevClient, row: dict) -> list[tuple[str, bool, float]]:
    questions = {
        key: {field: value for field, value in question.items() if field not in ("label", "src")}
        for key, question in row["questions"].items()
    }
    answers = client.ask(row["state"], questions)
    return [
        (question["src"], question["label"], answers[key])
        for key, question in row["questions"].items()
    ]


def auc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return float("nan")
    wins = sum(
        (positive > negative) + 0.5 * (positive == negative)
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def summarize(predictions: list[tuple[bool, float]], threshold: float) -> dict:
    positives = [probability for label, probability in predictions if label]
    negatives = [probability for label, probability in predictions if not label]
    true_positive_rate = sum(p >= threshold for p in positives) / len(positives) if positives else float("nan")
    true_negative_rate = sum(p < threshold for p in negatives) / len(negatives) if negatives else float("nan")
    return {
        "n": len(predictions),
        "positive_rate": len(positives) / len(predictions),
        "accuracy": sum((p >= threshold) == label for label, p in predictions) / len(predictions),
        "majority_accuracy": max(len(positives), len(negatives)) / len(predictions),
        "true_positive_rate": true_positive_rate,
        "true_negative_rate": true_negative_rate,
        "balanced_accuracy": (true_positive_rate + true_negative_rate) / 2,
        "auc": auc(positives, negatives),
        "mean_p_positive": sum(positives) / len(positives) if positives else float("nan"),
        "mean_p_negative": sum(negatives) / len(negatives) if negatives else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--kev-url", default=KEV_URL)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    client = KevClient(args.kev_url)
    rows = [json.loads(line) for line in args.data.open(encoding="utf-8")]
    with ThreadPoolExecutor(args.workers) as executor:
        predictions = [
            prediction
            for row_predictions in executor.map(lambda row: predict(client, row), rows)
            for prediction in row_predictions
        ]

    by_src = {}
    for src, label, probability in predictions:
        by_src.setdefault(src, []).append((label, probability))
    summary = {src: summarize(by_src[src], args.threshold) for src in sorted(by_src)}

    print(f"{'src':24s} {'n':>6s} {'yes%':>6s} {'acc':>6s} {'major':>6s} {'tpr':>6s} {'tnr':>6s} {'bal':>6s} {'auc':>6s}")
    for src, metrics in summary.items():
        print(
            f"{src:24s} {metrics['n']:6d} {metrics['positive_rate']:6.2f} {metrics['accuracy']:6.3f} "
            f"{metrics['majority_accuracy']:6.3f} {metrics['true_positive_rate']:6.2f} "
            f"{metrics['true_negative_rate']:6.2f} {metrics['balanced_accuracy']:6.3f} {metrics['auc']:6.3f}"
        )

    out_path = args.out or OUTPUT_DIR / f"{args.data.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"data": str(args.data), "kev_url": args.kev_url, "threshold": args.threshold, "summary": summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
