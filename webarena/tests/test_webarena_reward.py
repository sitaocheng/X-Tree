import pytest

from reward import ALPHA, DELTA, GAMMA, answer_f1, node_depth, node_reward, step_match

CLICKS = ["click('1')", "click('2')", "click('3')"]
ANSWER = "send_msg_to_user('The order total is $1,234.50 for Alice')"


def test_prefix_and_completion():
    assert node_reward(0, CLICKS, depth=1) == 0.0
    assert node_reward(1, CLICKS, depth=1) == pytest.approx((1 - ALPHA) / 3)
    assert node_reward(3, CLICKS, depth=1) == pytest.approx((1 - ALPHA) + ALPHA * (1 + GAMMA))


def test_depth_scales_completion_only():
    full = [node_reward(3, CLICKS, depth=d) for d in (1, 2, 3)]
    assert full[1] - full[0] == pytest.approx(ALPHA * GAMMA)
    assert full[2] - full[1] == pytest.approx(ALPHA * GAMMA)
    assert node_reward(2, CLICKS, depth=3) == node_reward(2, CLICKS, depth=1)


def test_depth_needs_two_actions():
    assert node_reward(1, ["click('1')"], depth=3) == pytest.approx(1.0)


def test_terminal_node_blends_answer_f1():
    node = ["click('1')", ANSWER]
    factor = 1 + GAMMA * 2
    assert node_reward(2, node, depth=2, answer_match=1.0) == pytest.approx(
        (1 - ALPHA - DELTA) + ALPHA * factor + DELTA)
    assert node_reward(2, node, depth=2, answer_match=0.6) == pytest.approx(
        (1 - ALPHA - DELTA) + ALPHA * factor + DELTA * 0.6)
    assert node_reward(1, node, depth=2) == pytest.approx((1 - ALPHA - DELTA) / 2)


def test_answer_f1():
    gold = "The order total is $1,234.50 for Alice"
    assert answer_f1("1234.50, Alice", gold) == pytest.approx(1.0)
    assert answer_f1("Bob paid 99", gold) == 0.0
    # Listing extra salient values lowers precision.
    assert 0.0 < answer_f1("Alice 1234.50 Bob Carol 17 42", gold) < 1.0
    # Without salient gold tokens the score is containment.
    assert answer_f1("yes, it is", "yes") == 1.0


def test_terminal_step_matches_on_grounded_answer():
    ok, f1 = step_match("send_msg_to_user('Alice spent $1234.50')", ANSWER)
    assert ok and f1 == pytest.approx(1.0)
    ok, f1 = step_match("send_msg_to_user('Bob')", ANSWER)
    assert not ok and f1 == 0.0
    assert step_match("click('1')", "click('1')") == (True, 0.0)
    assert step_match("click('2')", "click('1')") == (False, 0.0)
    assert step_match("", "click('1')") == (False, 0.0)


def test_node_depth():
    assert node_depth({"node_path": ["S9", "S3", "S1"], "level": 1}) == 3
    assert node_depth({"level": 2}) == 2
    assert node_depth({}) == 1
