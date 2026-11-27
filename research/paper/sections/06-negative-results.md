# 6. Negative results

- **No model spawns on its own (H4).** We offered spawn tools to T-Search, SearchSwarm-30B-A3B and Qwen3-4B in the peer (F) and tree (F-tree) protocols. None spawned a peer without being forced; F, F-tree and F-ss behaved like a single agent. One tree run with SearchSwarm did spawn 2 children.
- **An off-the-shelf wide-search model fails here.** WideSeek-R1-4B, in its native lead and subagent protocol, reached a team Recall@10 of 0.041 on 11 of the 20 pilot queries (ws-pilot), far below one T-Search agent.

Both results motivate training the swarm rather than prompting it (Section 7).
