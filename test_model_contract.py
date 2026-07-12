import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def class_methods(path, class_name):
    tree = ast.parse((ROOT / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
    raise AssertionError(f"{class_name} not found in {path}")


def assert_methods(path, class_name, expected):
    methods = class_methods(path, class_name)
    missing = set(expected) - methods
    assert not missing, f"{class_name} in {path} missing methods: {sorted(missing)}"


def test_fd_public_surface():
    assert_methods("models/FDloss/feature_extractor.py", "FeatureExtractor", {"__init__", "forward"})
    assert_methods("models/FDloss/fd_loss.py", "FrechetLoss", {"__init__", "forward"})


def test_backend_wrapper_surface():
    assert_methods(
        "models/tokenizer.py",
        "Tokenizer",
        {"train_mode", "eval_mode", "trainable_parameters", "standard_reconstruction", "extract_latents", "latent_to_image"},
    )
    assert_methods(
        "models/generator.py",
        "Generator",
        {"__init__", "eval_mode", "standard_generation"},
    )
    assert_methods(
        "models/iMF/converted_generator.py",
        "ConvertedImfWrapper",
        {"__init__", "_load_checkpoint", "generate"},
    )


def test_imf_checkpoint_routing():
    source = (ROOT / "models/iMF/generator.py").read_text()
    assert 'suffix == ".pth"' in source
    assert 'suffix == ".pt"' in source


if __name__ == "__main__":
    test_fd_public_surface()
    test_backend_wrapper_surface()
    test_imf_checkpoint_routing()
    print("model contract ok")
