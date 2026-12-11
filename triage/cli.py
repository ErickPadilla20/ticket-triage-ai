"""CLI mínima.

python -m triage.cli "Me cobraron dos veces este mes"
python -m triage.cli --classifier baseline "No puedo iniciar sesión"
"""
import argparse
import json

from .classifiers import get_classifier
from .review import RoutingPolicy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--classifier", default="llm", choices=["llm", "baseline"])
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    res = get_classifier(args.classifier).classify(args.text)
    review, reason = RoutingPolicy(confidence_threshold=args.threshold).needs_review(res)
    out = res.model_dump(mode="json") | {"needs_human_review": review, "route_reason": reason}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
