"""sid-train: Track B rollouts, rewards, ART trajectories, warm starts, RL and checkpoint evaluation.

Runs on the Linux GPU host (ART requires Linux + CUDA). A local controller host drives it over SSH via
ops/trackb/host/trackb.sh (or ops/colab/colab_rl.sh on Colab) and runs unit tests locally. See docs/track-b/README.md.
"""
