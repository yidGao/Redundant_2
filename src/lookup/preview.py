"""Write first-turn prompts from a freshly constructed panel, with no model dependencies."""

import json

import policy


def initial_messages():
    for task in policy.T:
        for interface in ("json", "balanced"):
            key = policy.state(task, (), interface)
            rotations = range(len(policy.actions(key))) if interface == "balanced" else range(1)
            for i in rotations:
                yield {
                    "key": key,
                    "i": i,
                    "user": policy.render(key, i),
                    "assistant_prefix": '{"choice":' if interface == "balanced" else "",
                }


if __name__ == "__main__":
    if len(policy.T) != policy.COUNT:
        raise ValueError("Unexpected number of tasks")
    with (policy.ROOT / "initial_prompts.jsonl").open("x", encoding="utf8") as out:
        for row in initial_messages():
            out.write(json.dumps(row, ensure_ascii=True) + "\n")
