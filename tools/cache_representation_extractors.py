import argparse
from models.FDloss.feature_extractor import FeatureExtractor
from metric.representation_evaluator import REPRESENTATION_EXTRACTORS


def parse_args():
    parser = argparse.ArgumentParser(description="Cache multi-representation evaluator weights")
    return parser.parse_args()


def main():
    parse_args()
    for _, extractor_name in REPRESENTATION_EXTRACTORS:
        print(f"Caching {extractor_name}...", flush=True)
        extractor = FeatureExtractor(extractor_name)
        parameter_count = sum(parameter.numel() for parameter in extractor.parameters())
        print(f"Cached {extractor_name}: {parameter_count:,} parameters", flush=True)
        del extractor


if __name__ == "__main__":
    main()
