// draft_top_k on CPU (contract and portable body in dflash.seismic): one work
// item per row, its K highest entries in one pass (`lib/core/top_k`).

use lib::core::top_k::{self, SMALL_K};

#[inline(always)]
fn draft_top_k<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let count = cx.dim_k() as usize;
    if count == 0 {
        return;
    }
    let line = cx.arg_logits().row([row, 0]);
    let write = |values: &[f32], tokens: &[i64]| {
        for (rank, (&value, &token)) in values.iter().zip(tokens).enumerate() {
            let at = row * count + rank;
            // SAFETY: each work item writes its own rows.
            unsafe {
                cx.arg_candidates().set([at, 0], token as i32);
                cx.arg_candidates().set([at, 1], 0);
                cx.arg_unary().set([row, rank], value);
            }
        }
    };
    if count <= SMALL_K {
        let mut values = [f32::NEG_INFINITY; SMALL_K];
        let mut tokens = [i64::MAX; SMALL_K];
        top_k::select(line, &mut values[..count], &mut tokens[..count]);
        write(&values[..count], &tokens[..count]);
    } else {
        let mut values = vec![f32::NEG_INFINITY; count];
        let mut tokens = vec![i64::MAX; count];
        top_k::select(line, &mut values, &mut tokens);
        write(&values, &tokens);
    }
}
