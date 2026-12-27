"""The KL helpers agree with torch.distributions, and the package does not need TorchScript."""
from pathlib import Path

import torch
from torch.distributions import Gamma, Normal, kl_divergence

import laior
import laior.distributions.EuclideanNormal  # noqa: F401  (needs none of the optional packages)
from laior.distributions.utils import euclidean_kl_div, gamma_kl_div


def test_euclidean_kl_div_matches_torch():
    mean1, logvar1, mean2, logvar2 = torch.randn(4, 200, dtype=torch.float64)
    expected = kl_divergence(Normal(mean1, (logvar1 / 2).exp()), Normal(mean2, (logvar2 / 2).exp()))
    torch.testing.assert_close(euclidean_kl_div(mean1, logvar1, mean2, logvar2), expected)


def test_gamma_kl_div_matches_torch():
    a1, a2 = torch.rand(2, 200, dtype=torch.float64) * 5 + 0.5
    logb1, logb2 = torch.randn(2, 200, dtype=torch.float64)
    expected = kl_divergence(Gamma(a1, logb1.exp()), Gamma(a2, logb2.exp()))
    torch.testing.assert_close(gamma_kl_div(a1, logb1, a2, logb2), expected)


def test_package_does_not_use_torchscript():
    # PyTorch 2.16 removed torch.jit.script.
    package = Path(laior.__file__).parent
    sources = [p for p in package.rglob("*.py") if "tests" not in p.parts]
    assert sources
    assert [str(p.relative_to(package)) for p in sources if "torch.jit" in p.read_text(encoding="utf-8")] == []
