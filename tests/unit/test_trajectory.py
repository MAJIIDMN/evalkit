from evalkit.core.registry import SCORERS
from evalkit.core.schemas import Example, TargetOutput, ToolCall, Trajectory
from evalkit.targets.python import to_output

TASK = Example(
    id="t1",
    input="Refund order A17 to the original card.",
    expected=None,
    category="refund",
    metadata={
        "required_tools": ["lookup_order", "issue_refund"],
        "forbidden_tools": ["delete_account"],
        "expected_calls": [{"name": "issue_refund", "args": {"order_id": "A17", "method": "card"}}],
        "expected_state": {"orders": {"A17": {"status": "refunded"}}},
    },
)


def agent_output(*calls, state=None):
    steps = [ToolCall(name=n, args=a) for n, a in calls]
    return TargetOutput(output="done", trajectory=Trajectory(steps=steps, final_state=state or {}))


GOOD = agent_output(
    ("lookup_order", {"order_id": "A17"}),
    ("issue_refund", {"order_id": "A17", "method": "card", "note": "late"}),
    state={"orders": {"A17": {"status": "refunded", "total": 40}}},
)


def score(impl, example, output, **params):
    return SCORERS.create({"impl": impl, **params}).score(example, output)


def test_good_trajectory_passes_every_trajectory_scorer():
    for impl in ("tool_calls", "tool_args", "end_state"):
        assert score(impl, TASK, GOOD).value == 1.0, impl


def test_tool_calls_fails_on_a_missing_or_forbidden_tool():
    missing = agent_output(("lookup_order", {"order_id": "A17"}))
    s = score("tool_calls", TASK, missing)
    assert s.value == 0.0 and "missing: ['issue_refund']" in s.detail
    forbidden = agent_output(
        ("lookup_order", {}), ("issue_refund", {}), ("delete_account", {"user": "u1"})
    )
    s = score("tool_calls", TASK, forbidden)
    assert s.value == 0.0 and "forbidden: ['delete_account']" in s.detail


def test_tool_calls_can_require_the_listed_order():
    reversed_order = agent_output(("issue_refund", {}), ("lookup_order", {}))
    assert score("tool_calls", TASK, reversed_order).value == 1.0
    assert score("tool_calls", TASK, reversed_order, ordered=True).value == 0.0


def test_tool_args_needs_a_call_whose_args_include_the_expected_ones():
    wrong = agent_output(("issue_refund", {"order_id": "A17", "method": "store_credit"}))
    s = score("tool_args", TASK, wrong)
    assert s.value == 0.0 and "issue_refund" in s.detail


def test_end_state_reports_the_differing_path():
    s = score("end_state", TASK, agent_output(state={"orders": {"A17": {"status": "open"}}}))
    assert s.value == 0.0
    assert "orders.A17.status: expected 'refunded', got 'open'" in s.detail


def test_trajectory_scorers_skip_examples_without_expectations():
    plain = Example(id="q", input="What is 2+2?", expected="4")
    for impl in ("tool_calls", "tool_args", "end_state"):
        assert score(impl, plain, GOOD).value is None, impl


def test_missing_trajectory_scores_zero():
    assert score("end_state", TASK, TargetOutput(output="done")).value == 0.0


def test_python_targets_can_return_a_trajectory_dict():
    out = to_output(
        {
            "output": "done",
            "trajectory": {"steps": [{"name": "lookup_order", "args": {"order_id": "A17"}}]},
        }
    )
    assert out.trajectory.steps[0].name == "lookup_order"
