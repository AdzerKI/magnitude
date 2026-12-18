// A row's K highest entries in (value descending, token ascending) order, in
// a single pass that scans 16-float chunks so the common below-threshold case
// vectorizes without per-element branches. Shared by `draft_top_k` and
// `selection_logprobs`.

/// The largest K the selections hold on the stack.
pub const SMALL_K: usize = 64;
const CHUNK: usize = 16;

#[inline(always)]
fn insert(values: &mut [f32], tokens: &mut [i64], threshold: &mut f32, value: f32, token: i64) {
    let last = values.len() - 1;
    if value > *threshold || (value == *threshold && token < tokens[last]) {
        let mut pos = last;
        while pos > 0
            && (value > values[pos - 1]
                || (value == values[pos - 1] && token < tokens[pos - 1]))
        {
            values[pos] = values[pos - 1];
            tokens[pos] = tokens[pos - 1];
            pos -= 1;
        }
        values[pos] = value;
        tokens[pos] = token;
        *threshold = values[last];
    }
}

/// The `values.len()` highest entries of `line` into `values` and `tokens`,
/// which start as -inf and `i64::MAX`.
#[inline(always)]
pub fn select(line: &[f32], values: &mut [f32], tokens: &mut [i64]) {
    let mut threshold = f32::NEG_INFINITY;
    let mut base_token = 0usize;
    let chunks = line.chunks_exact(CHUNK);
    let remainder = chunks.remainder();
    for chunk in chunks {
        let mut any = false;
        for &v in chunk {
            any |= v >= threshold;
        }
        if any {
            for (offset, &value) in chunk.iter().enumerate() {
                if value >= threshold {
                    insert(values, tokens, &mut threshold, value, (base_token + offset) as i64);
                }
            }
        }
        base_token += CHUNK;
    }
    for (offset, &value) in remainder.iter().enumerate() {
        if value >= threshold {
            insert(values, tokens, &mut threshold, value, (base_token + offset) as i64);
        }
    }
}
