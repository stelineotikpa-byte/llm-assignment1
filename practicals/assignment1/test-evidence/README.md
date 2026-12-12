# Student tests and deliberate bug

Run from `practicals/` with the course environment: `python -B -m pytest -q -p no:cacheprovider assignment1/tests`. See [full-suite.txt](full-suite.txt) for the recorded output.

| Test | Expected behavior and bug caught | Limitation |
|---|---|---|
| `test_attention_averages_only_visible_values` | With Q and K zero and identity value/output projections, the first components are prefix averages: 2, 3, 6. Removing the mask gives 6 at every position. | Equal scores cannot detect incorrect score scaling or query/key calculations. |
| `test_loss_ignores_masked_target_and_preserves_alignment` | The loss is the mean negative log probability of token 4 at position 0 and token 7 at position 2; `-100` contributes nothing. Detects an extra target shift or inclusion of the masked position. | Uses the returned logits to calculate the reference, so it does not verify how those logits were produced. |
| `test_train_step_clips_update_but_reports_original_norm` | For `loss = 5 * weight`, the stale gradient 100 must be discarded. The new norm is 5, but SGD must use a gradient of about 1 and change the weight from 2 to 1.5. | Uses one scalar and SGD, so it does not establish joint clipping across multiple parameters or test AdamW. |

The bug was introduced only in a temporary copy of `assignment1/code` and `assignment1/tests`. From the temporary root containing `code/` and `tests/`, apply [the one-line diff](missing-causal-mask.diff) with `git apply -p2 /path/to/missing-causal-mask.diff`, then run `python -B -m pytest -q -p no:cacheprovider tests/test_student.py::test_attention_averages_only_visible_values`. See [failure](bug-failure.txt) and [pass after restoring the mask](restored-pass.txt). The working implementation retained its mask throughout.

AI assistance: I chose the three test behaviours and the mask bug, and identified the equal-score test's limitation. I used an AI coding agent to implement the tests and run the isolated demonstration. See the [report](../report.md) for the full declaration.
