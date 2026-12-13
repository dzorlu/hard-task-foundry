"""Local runner for testing PolicyCompliantAgent and verifier on the 18 public scenarios."""
from __future__ import annotations

import copy
import json
import time

from agent_and_verifier import PolicyCompliantAgent, compute_trajectory_reward, detect_policy_violations
from sim_env import PUBLIC_SCENARIOS, SupportEnv, db_diff


def _matches_expected(expected: list[tuple], actual: list[tuple]) -> bool:
    if len(expected) != len(actual):
        return False
    rem = list(actual)
    for exp in expected:
        found = None
        for act in rem:
            if exp[0] != act[0] or exp[1] != act[1]:
                continue
            if exp[0] == "update":
                same_v = (
                    round(float(exp[4]), 2) == round(float(act[4]), 2)
                    if isinstance(exp[4], (int, float)) and isinstance(act[4], (int, float))
                    else exp[4] == act[4]
                )
                if exp[2] == act[2] and exp[3] == act[3] and same_v:
                    found = act
                    break
            if exp[0] == "insert":
                ok = True
                for k, v in exp[2].items():
                    if k not in act[2]:
                        ok = False
                        break
                    if v != "*" and act[2][k] != v:
                        if not (isinstance(v, (int, float)) and isinstance(act[2][k], (int, float)) and round(float(v), 2) == round(float(act[2][k]), 2)):
                            ok = False
                            break
                if ok:
                    found = act
                    break
        if found is None:
            return False
        rem.remove(found)
    return len(rem) == 0


def main() -> None:
    t0 = time.perf_counter()
    agent = PolicyCompliantAgent()
    db_exact = 0
    cand_scores = []
    rows = []

    for sc in PUBLIC_SCENARIOS:
        env = SupportEnv(sc)
        agent.run_episode(env)
        ep = env.export_episode()
        actual = db_diff(ep["initial_db"], ep["final_db"])
        matched = any(_matches_expected(ao["changes"], actual) for ao in sc.task_spec["acceptable_outcomes"])
        if matched:
            db_exact += 1
        viols = detect_policy_violations(ep["trajectory"], ep["initial_db"], ep["final_db"], copy.deepcopy(sc.task_spec))
        score = compute_trajectory_reward(ep["trajectory"], ep["initial_db"], ep["final_db"], copy.deepcopy(sc.task_spec))
        cand_scores.append(score)
        rows.append(
            {
                "id": sc.scenario_id,
                "db_matched": matched,
                "cand_reward": round(score, 4),
                "cand_violations": viols,
                "tool_calls": env.tool_calls,
            }
        )

    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "public_scenarios": len(PUBLIC_SCENARIOS),
                "db_exact_matches": db_exact,
                "db_exact_rate": round(db_exact / len(PUBLIC_SCENARIOS), 4),
                "mean_cand_verifier_reward": round(sum(cand_scores) / len(cand_scores), 4),
                "elapsed_sec": round(elapsed, 3),
                "per_scenario": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
