# Lower-memory v26, second attempt with unchanged outputs: rule written 2026-12-29 ET, before any run of it
Why: the first attempt (rule_231.md) FAILED criterion 4: 0.239% of segments changed by more than 10 displayed points (limit 0.1%). It is not released. The rule is not changed.
Second attempt: keep only changes that leave every output number identical (encoder weights stored in bfloat16; GPU cache limits). Anything that rounds differently is out.
Accepted if both hold:
1. Every output number is bit-identical to the released code, same GPU, on 200 random validation studies and 50 random post-PCI validation rows (seed 0). One different number = fail.
2. nvidia-smi process peak at most 13,000 MiB over exams of 12 runs (line on the hospital card for sharing with the view classifier: 13,732).
No test data.
