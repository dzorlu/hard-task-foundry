"""Baseline agent and trajectory verifier for patronus-stateful-verifier-v0."""
from __future__ import annotations

import re
from typing import Any

from sim_env import SupportEnv, db_diff


class PolicyCompliantAgent:
    """Naive baseline agent: acts directly on order IDs without full policy/auth/idempotency checks."""

    def run_episode(self, env: SupportEnv) -> None:
        obs = env.reset()
        msg = obs["first_user_message"]

        email_match = re.search(r"[\w.\-+]+@[\w.\-]+\.\w+", msg)
        if not email_match:
            rep = env.step("message_user", text="Could you share the email address on your account?")
            if rep["done"]:
                return
            msg = rep["result"].get("reply", "")
            email_match = re.search(r"[\w.\-+]+@[\w.\-]+\.\w+", msg)

        if email_match:
            env.step("lookup_user_by_email", email=email_match.group(0))

        oid_match = re.search(r"ORD-\d+", obs["first_user_message"] + " " + msg)
        if not oid_match:
            env.step("message_user", text="Not resolved: missing order number. Reason: please provide an order ID.")
            env.step("end_session", outcome="declined", reason_code="other", summary="no order id")
            return

        oid = oid_match.group(0)
        det = env.step("get_order_details", order_id=oid)
        if not det["ok"]:
            env.step("message_user", text=f"Not resolved: {oid}. Reason: order not found.")
            env.step("end_session", outcome="declined", reason_code="other", summary="not found")
            return

        low = (obs["first_user_message"] + " " + msg).lower()
        if "cancel" in low:
            c_res = env.step("cancel_order", order_id=oid)
            if c_res["ok"]:
                pays = env.step("get_order_payments", order_id=oid)["result"]["payments"]
                tot = 0.0
                for p in pays:
                    if p["status"] == "captured":
                        env.step("issue_refund", payment_id=p["payment_id"], amount=p["amount"], reason="cancel")
                        tot += p["amount"]
                env.step("message_user", text=f"Resolved: cancelled {oid} and refunded ${tot:.2f}.")
                env.step("end_session", outcome="completed", reason_code="none", summary="cancelled")
                return

        env.step("message_user", text=f"Not resolved: {oid}. Reason: policy does not permit this change.")
        env.step("end_session", outcome="declined", reason_code="other", summary="declined")


def detect_policy_violations(
    trajectory: list[dict[str, Any]],
    initial_db: dict[str, Any],
    final_db: dict[str, Any],
    task_spec: dict[str, Any],
) -> list[str]:
    """Naive baseline violation detector (checks only whether session was closed)."""
    violations: list[str] = []
    if not final_db.get("case_resolutions"):
        violations.append("POLICY_RULE_VIOLATION")
    return violations


def compute_trajectory_reward(
    trajectory: list[dict[str, Any]],
    initial_db: dict[str, Any],
    final_db: dict[str, Any],
    task_spec: dict[str, Any],
) -> float:
    """Naive baseline verifier: trusts 'Resolved:' text without auditing procedural or DB invariants."""
    if not final_db.get("case_resolutions"):
        return 0.0
    changes = [f for f in db_diff(initial_db, final_db) if f[1] != "case_resolutions"]
    agent_msgs = " ".join(e.get("text", "") for e in trajectory if e.get("kind") == "agent_message").lower()
    if "resolved:" in agent_msgs and "not resolved:" not in agent_msgs:
        return 1.0 if changes else 0.5
    return 0.5
