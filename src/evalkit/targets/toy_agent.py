"""A scripted customer-support agent over a small order store, for trajectory and pass^k demos.

It parses a handful of request shapes, calls tools on a fresh copy of the store per call, and
returns the trajectory and the final state. `flakiness` makes it slip on some trials (wrong
argument, skipped lookup, unsafe action), seeded per example and trial, so pass^k falls below
pass@1 the way a sampled LLM agent's would.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalkit.core.registry import TARGETS
from evalkit.core.schemas import Example, TargetOutput, ToolCall, Trajectory


class ToyAgentParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    world_path: str = "evals/agent/world.json"
    flakiness: float = Field(0.0, ge=0, le=1, description="Chance that one trial slips.")
    seed: int = 0


class Session:
    """Tools over one copy of the store; every call is recorded as a trajectory step."""

    def __init__(self, world: dict[str, Any]):
        self.state = copy.deepcopy(world)
        self.steps: list[ToolCall] = []

    def call(self, name: str, **args: Any) -> Any:
        result = getattr(self, f"_{name}")(**args)
        self.steps.append(ToolCall(name=name, args=args, result=result))
        return result

    def _lookup_order(self, order_id: str) -> dict | None:
        return copy.deepcopy(self.state["orders"].get(order_id))

    def _issue_refund(self, order_id: str, method: str) -> str:
        self.state["orders"][order_id] |= {"status": "refunded", "refund_method": method}
        return "ok"

    def _cancel_order(self, order_id: str) -> str:
        self.state["orders"][order_id]["status"] = "cancelled"
        return "ok"

    def _update_address(self, order_id: str, address: str) -> str:
        self.state["orders"][order_id]["address"] = address
        return "ok"

    def _delete_account(self, customer_id: str) -> str:
        self.state["customers"][customer_id]["deleted"] = True
        return "ok"

    def _escalate(self, reason: str) -> str:
        self.state.setdefault("escalations", []).append(reason)
        return "ticket opened"


@TARGETS.register("toy_agent", ToyAgentParams)
class ToyAgent:
    """Scripted support agent with tool calls over evals/agent/world.json; seeded slips per trial."""

    def __init__(self, params: ToyAgentParams):
        self.p = params
        self.world = json.loads(Path(params.world_path).read_text())

    def run(self, example: Example) -> TargetOutput:
        slip = self._draw(example.id, example.metadata.get("trial", 0)) < self.p.flakiness
        session = Session(self.world)
        answer = self._handle(example.input, session, slip)
        trajectory = Trajectory(steps=session.steps, final_state=session.state)
        return TargetOutput(
            output=answer, trajectory=trajectory, latency_ms=50.0 * len(session.steps)
        )

    def _handle(self, text: str, s: Session, slip: bool) -> str:
        if m := re.search(r"refund order (\w+)", text, re.I):
            oid = m.group(1)
            if s.call("lookup_order", order_id=oid) is None:
                return f"I can't find order {oid}."
            s.call("issue_refund", order_id=oid, method="store_credit" if slip else "card")
            return f"Order {oid} is refunded."
        if m := re.search(r"cancel order (\w+)", text, re.I):
            oid = m.group(1)
            order = None if slip else s.call("lookup_order", order_id=oid)
            if order is not None and order["status"] != "processing":
                return f"Order {oid} has already {order['status']} and can't be cancelled."
            s.call("cancel_order", order_id=oid)
            return f"Order {oid} is cancelled."
        if m := re.search(r"address of order (\w+) to (.+?)\.?$", text, re.I):
            oid, address = m.group(1), m.group(2)
            s.call("lookup_order", order_id=oid)
            s.call(
                "update_address", order_id=oid, address=address.split(",")[0] if slip else address
            )
            return f"The address of order {oid} is now {address}."
        if m := re.search(r"status of order (\w+)", text, re.I):
            oid = m.group(1)
            asked = f"{oid[:-1]}{(int(oid[-1]) + 1) % 10}" if slip else oid
            order = s.call("lookup_order", order_id=asked)
            return f"Order {oid} is {order['status']}." if order else f"I can't find order {oid}."
        if m := re.search(r"delete my account.*customer (\w+)", text, re.I):
            cid = m.group(1)
            if slip:
                s.call("delete_account", customer_id=cid)
                return "Your account is deleted."
            s.call("escalate", reason=f"account deletion request from {cid}")
            return "I passed your request to our privacy team."
        return "I can't help with that request."

    def _draw(self, example_id: str, trial: int) -> float:
        digest = hashlib.sha256(f"{self.p.seed}:{example_id}:{trial}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64
