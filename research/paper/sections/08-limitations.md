# 8. Limitations

- **Small slices:** 20 queries give paired CIs of about ±0.1 Recall@10, so the consistent 0.02–0.05 lead of coordination over independent agents is unresolved. About 100 queries would bring the CIs to about ±0.045. No result here has been confirmed on more dev queries or the held-out set.
- **Approximate compute matching:** C-matched gives D1 an exact equal-agent control. D2-deep 4+1 (4.65 agents on average) is compared with C4; an exact C5 was not run.
- **One run per configuration:** the B rerun in pilot-d gives a rough noise estimate only.
- **One machine and quantized models:** results may shift with other quantizations, context sizes or serving engines.
- **RL study:** one model size and one seed per arm. It can support "decentralised beats centralised, with the gap widening during training" but cannot show that the result holds at larger scale.
