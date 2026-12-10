---
name: dobot-xtrainer-index
description: Entry point for shared manipulation skills and Dobot X-Trainer camera axes, dual-arm clearance, motion budgets, and Direct gripper contracts.
---

# Dobot X-Trainer skill index

Read `general/index.md` and `general/SKILL.md` for shared manipulation workflow,
evidence verification, and recovery methods. Reuse those shared procedures rather
than duplicating them.

Read the following Dobot X-Trainer supplements once when planning camera
grounding, dual-arm motion, bimanual coordination, or return-to-reset postures:

| Path | Read when |
|---|---|
| `dobot_xtrainer/perception-reference.md` | Mapping `top` / `left_wrist` / `right_wrist` image axes to world coordinates, running pure-RGB triangulation, or resolving `valid=false` |
| `dobot_xtrainer/robot-reference.md` | Avoiding wrist D405 and Link5 inter-arm collisions, coordinating bimanual holds/insertions, sizing `max_steps`, or using single-call full-stroke Direct grippers |

Use `list_skills` without arguments to inspect all paths under `general/` and
`dobot_xtrainer/`, and `read_skill` to read any path. Guidance never overrides
current sensor observations, safety rejections, or the user's instruction.
