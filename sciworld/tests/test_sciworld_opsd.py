import pytest
from conftest import SW, load

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")  # RLVMR's verl, on the path through RLVMR_DIR
opsd = load("rlvmr_files/verl/trainer/ppo/opsd_utils.py", "opsd_utils")

BANK = f"{SW}/data/bank"


def test_gate_and_gradient():
    torch.manual_seed(0)
    student = torch.randn(3, 20, requires_grad=True)
    teacher = torch.randn(3, 20)
    mask = (torch.rand(3, 20) > 0.3).float()
    loss, _ = opsd.compute_opsd_loss(student, teacher, mask, gate_beta=5.0, gate_tau=0.1)
    gate = torch.sigmoid(5.0 * (teacher - student.detach() - 0.1))
    assert torch.allclose(loss, (gate * (teacher - student) * mask).sum() / mask.sum())
    (grad,) = torch.autograd.grad(loss, student)
    assert torch.allclose(grad, -gate * mask / mask.sum())  # the gate carries no gradient


def test_gate_deadband():
    student = torch.zeros(1, 3)
    teacher = torch.tensor([[0.05, 0.1, 1.0]])  # below, at, and above tau
    _, m = opsd.compute_opsd_loss(student, teacher, torch.ones(1, 3), gate_beta=5.0, gate_tau=0.1)
    g = torch.sigmoid(5.0 * (teacher - 0.1))
    assert g[0, 0] < 0.5 and g[0, 1] == 0.5 and g[0, 2] > 0.5
    assert abs(m["opsd/gate_mean"] - g.mean().item()) < 1e-6


def test_retrieval_uses_the_task_line_only():
    p = opsd.SkillProvider(BANK)
    boil = ("Your task is to boil water. For compounds without a boiling point, combusting the substance "
            "is also acceptable. First, focus on the substance.\nThis room is called the kitchen.")
    assert "TASK TYPE: boil" in p.get_privileged_info_from_prompt(boil)
    # keywords in the observation must not route the prompt
    obs_only = "Your task is to do something.\nIn it, you see: compounds, an animal to move"
    assert "TASK TYPE" not in p.get_privileged_info_from_prompt(obs_only)


def test_slotted_focus_is_stripped_for_identification_families_only():
    p = opsd.SkillProvider(BANK)
    raw = open(f"{BANK}/find_animal.md").read()
    assert "focus on <obj>" in raw
    assert "focus on <obj>" not in p.skill_contents["find_animal"]
    assert "pick up <obj>" in p.skill_contents["find_animal"]
    assert p.skill_contents["boil"] == open(f"{BANK}/boil.md").read().strip()
