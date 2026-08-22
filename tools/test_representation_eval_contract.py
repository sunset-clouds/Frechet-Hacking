import numpy as np
import torch

from metric.representation_evaluator import frechet_distance, inception_score
from models.iMF.checkpoint import extract_official_imf_state, validate_official_imf_load


def test_frechet_identity():
    mu = np.array([0.5, -0.25], dtype=np.float64)
    sigma = np.array([[1.0, 0.1], [0.1, 0.5]], dtype=np.float64)
    assert abs(frechet_distance(mu, sigma, mu, sigma)) < 1e-6


def test_inception_score_contract():
    logits = torch.randn(100, 10, generator=torch.Generator().manual_seed(1))
    mean, std = inception_score(logits)
    assert mean > 1.0
    assert std >= 0.0


def test_released_checkpoint_key_conversion():
    state = extract_official_imf_state(
        {
            "model": {
                "module.net.head.linear.weight": torch.ones(1),
                "net.u_final_layer.linear.linear.weight": torch.ones(1),
            }
        }
    )
    assert list(state) == [
        "net.head._flax_linear.weight",
        "net.u_final_layer.linear._flax_linear.weight",
    ]
    validate_official_imf_load(["net.v_final_layer.linear.weight"], [])


if __name__ == "__main__":
    test_frechet_identity()
    test_inception_score_contract()
    test_released_checkpoint_key_conversion()
    print("representation evaluation contract ok")
