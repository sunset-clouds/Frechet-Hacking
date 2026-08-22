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


def test_fd_loss_released_checkpoint_routing():
    from models.iMF.checkpoint import extract_official_imf_state

    checkpoint = {
        "model": {
            "net.block.linear.weight": object(),
            "net.label.embedding.weight": object(),
            "net.u_final_layer.linear.linear.weight": object(),
        }
    }
    state = extract_official_imf_state(checkpoint)
    assert set(state) == {
        "net.block._flax_linear.weight",
        "net.label._flax_embedding.weight",
        "net.u_final_layer.linear._flax_linear.weight",
    }


def test_representation_evaluator_surface():
    source = (ROOT / "metric/representation_evaluator.py").read_text()
    for column in ("Incep.", "ConvNeXt", "DINOv2", "MAE", "SigLIP", "CLIP"):
        assert f'"{column}"' in source


def test_representation_eval_is_self_contained():
    inception = (ROOT / "models/FDloss/inception.py").read_text()
    assert "weights-inception-2015-12-05-6726825d.pth" in inception
    assert "5c03b8112fec8b9432631e4ce053c0d918cc24bc" in inception
    assert "F.max_pool2d(x, 3, 1, 1)" in inception

    utils_source = (ROOT / "models/FDloss/utils.py").read_text()
    assert "from models.FDloss.inception import load_inception" in utils_source


if __name__ == "__main__":
    test_fd_public_surface()
    test_backend_wrapper_surface()
    test_imf_checkpoint_routing()
    test_fd_loss_released_checkpoint_routing()
    test_representation_evaluator_surface()
    test_representation_eval_is_self_contained()
    print("model contract ok")
