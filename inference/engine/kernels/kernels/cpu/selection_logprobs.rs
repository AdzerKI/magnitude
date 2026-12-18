// selection_logprobs on CPU (contract and portable body in sampling.seismic):
// one work item per row.

use lib::core::reduce;
use lib::core::top_k::{self, SMALL_K};

#[inline(always)]
fn selection_logprobs<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let count = cx.dim_k() as usize;
    assert!(count <= SMALL_K, "selection_logprobs serves at most {SMALL_K} tokens");
    let line = cx.arg_logits().row([row, 0]);
    let maximum = reduce::max(line);
    let normalizer = maximum + reduce::sum_exp(line, maximum).ln();
    let selection = cx.arg_selection();
    let selected = if selection.get([row, 1]) == 0 {
        line[selection.get([row, 0]) as usize] - normalizer
    } else {
        f32::NEG_INFINITY
    };
    let mut values = [f32::NEG_INFINITY; SMALL_K];
    let mut tokens = [i64::MAX; SMALL_K];
    top_k::select(line, &mut values[..count], &mut tokens[..count]);
    // SAFETY: each work item writes its own row.
    unsafe {
        cx.arg_logprobs().set([row, 0], selected);
        for rank in 0..count {
            cx.arg_tokens().set([row, rank], tokens[rank] as i32);
            cx.arg_logprobs().set([row, rank + 1], values[rank] - normalizer);
        }
    }
}
