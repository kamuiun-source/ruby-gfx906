# What of the Qwen3.8-27B work carries over to a later dense model

For a Qwen4 27B: what is general, what has to be looked at again.

**General (works on any model that uses these matrix types or classes)**
- `src/kernels/mv_wide.inc` (`G9_MV_WIDE`, `G9_MV_Q4KN`): 5 to 8 columns of a matrix in one launch. The choice is by matrix
  type, layout and number of columns, not by model. The table was measured on the shapes of two 27B files (UD-IQ3_XXS, Q4_K_M):
  measure again for other files with `g9-vbench MODEL --mv`.
- `tools/g9-vbench.cpp`: time of a pass at 1 to 8 tokens, `--check` (bits against one token at a time), `--mv` (each matrix).
- Copied-text drafts (`CopyCtl` in `src/core/spec_ctl.h`, `G9_LOOKUP`): how many copied tokens to check, by how often copies broke
  off in this reply and the measured time of a pass. Any dense model; its first pass times are UD-IQ3_XXS ones, replaced as it runs.
- Layout of a half matrix taken from the whole one (`TensorSlice::full`, `src/core/model.*`): any split by rows needs it.

**Row split (`G9_RSPLIT`)**
- On Qwen3.8-27B it is unfinished and refused unless `G9_RSPLIT_DENSE=1` is set: short prompts gave the one-card text, long prompts and
  speed are untested.
- Shared with Qwen4: the heads and their joins, the output head, the merge of the candidates, the exchange itself (`tsplit.inc`,
  `qwen4_rsplit.inc`).
- `ffn_dense_rs` in `rsplit27.inc`: any dense SwiGLU feed-forward (gate, up, down) with an even number of rows.
- `rs_draft_head` in `rsplit27.inc`: an MTP head that shares the model output head.

**Tied to the Qwen3.8-27B layers: check these first**
- Attention kernels for several query tokens (`layer_attn`, `AQN` = 5): written for 6 query heads a KV head. Other ratios
  take the slower path; more than 5 query tokens do not fit the local memory.
- `G9_GDN_COLS`: the GDN layer shape.
- Which matrices are cut (`rs_slice`): the tensor names of this family.
