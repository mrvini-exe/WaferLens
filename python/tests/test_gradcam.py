import pytest
import torch
import torch.nn.functional as F

from waferlens.data.encode import encode_batch
from waferlens.gradcam import grad_cam
from waferlens.model import WaferNetMini


@pytest.fixture
def model():
    torch.manual_seed(0)
    return WaferNetMini().eval()


@pytest.fixture
def x():
    g = torch.Generator().manual_seed(0)
    return encode_batch(torch.randint(3, (5, 64, 64), generator=g).to(torch.uint8))


def test_equals_closed_form_cam(model, x):
    # With global average pooling and one linear layer, d logit_c / d A_k is
    # w_ck / (H * W) everywhere, so Grad-CAM reduces to classic CAM.
    target = torch.tensor([0, 1, 2, 3, 4])
    features = model.blocks(x).detach()
    raw = F.relu(torch.einsum("nk,nkhw->nhw", model.head.weight[target], features))
    raw = F.interpolate(raw[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
    peak = raw.amax((1, 2), keepdim=True)
    expected = torch.where(peak > 0, raw / peak.clamp_min(1e-12), raw)
    assert torch.allclose(grad_cam(model, x, target), expected, atol=1e-5)


def test_defaults_to_the_predicted_class(model, x):
    assert torch.equal(grad_cam(model, x), grad_cam(model, x, model(x).argmax(1)))


def test_batching_does_not_mix_wafers(model, x):
    single = torch.cat([grad_cam(model, x[i : i + 1], torch.tensor([2])) for i in range(5)])
    assert torch.allclose(grad_cam(model, x, torch.full((5,), 2)), single, atol=1e-5)


def test_no_positive_evidence_gives_zeros_not_nan(model, x):
    with torch.no_grad():
        model.head.weight.fill_(-1.0)
    assert torch.equal(grad_cam(model, x), torch.zeros(5, 64, 64))


def test_leaves_the_model_untouched(model, x):
    grad_cam(model, x)
    assert all(p.grad is None for p in model.parameters())
    assert not model.cam_layer._forward_hooks


def test_rejects_training_mode(model, x):
    # Batch norm would use batch statistics and mix the wafers together.
    with pytest.raises(ValueError, match="eval"):
        grad_cam(model.train(), x)
