"""sid-train: Track B rollouts, rewards, ART trajectories, warm starts, RL and checkpoint evaluation.

Runs on the rented GPU box only (ART needs Linux + CUDA). The Air drives it over SSH with
ops/trackb/air/trackb.sh; this Mac only develops and tests it. See docs/track-b/README.md.
"""
