use crate::time::{BankShape, StackRouting, decode_reads, expert_steps};
use magnitude_executor::{EvictionRecency, RoutingPromotions, replay_routing, replay_routing_promotions};
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct ReplayArgs {
    #[arg(long, value_name = "FILE", help = "A streamed `time` run's result.json")]
    record: PathBuf,
    #[arg(long, value_delimiter = ',', help = "Records a layer the bank holds; the recorded bank's when absent")]
    slots: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "0", help = "Reads a promotion must save to earn its copy")]
    hits: Vec<f64>,
    #[arg(long, value_delimiter = ',', default_value = "96", help = "Promotions a step completes at most")]
    most: Vec<usize>,
    #[arg(long, default_value_t = 4, help = "Promotions asked at once")]
    budget: usize,
    #[arg(long, default_value_t = 4, help = "Windows each mean is taken over")]
    windows: usize,
}

pub fn run(args: &ReplayArgs) -> Result<(), String> {
    let text = std::fs::read_to_string(&args.record).map_err(|error| format!("{}: {error}", args.record.display()))?;
    let record: Value = serde_json::from_str(&text).map_err(|error| format!("{}: {error}", args.record.display()))?;
    let cells = record["measurements"]["speed"].as_array().ok_or("the record has no speed cells")?;
    for cell in cells.iter().filter(|cell| cell["detail"]["expert_bank"].is_object()) {
        let detail = &cell["detail"];
        let shape = BankShape::of(&detail["expert_bank"])?;
        let (warm, measured) = expert_steps(detail)?;
        let live = warm.iter().chain(&measured).map(|step| missed(step)).collect::<Result<Vec<_>, _>>()?;
        let reads = decode_reads(&warm, &measured)?;
        let StackRouting { groups, held, reads } = StackRouting::of(&shape.layers, &shape.stacks, &shape.held, &reads);
        let visits = shape.layers.len();
        let by_step = |misses: &[u64]| misses.chunks(visits).map(|step| step.iter().sum()).collect::<Vec<u64>>();
        let show = |records: &[usize], rule: Value, misses: &[u64], promotions: Option<&[u64]>| {
            println!(
                "{}",
                json!({
                    "context": cell["context"],
                    "records": records,
                    "rule": rule,
                    "misses_per_step": means(misses, args.windows),
                    "promotions_per_step": promotions.map(|promotions| means(promotions, args.windows)),
                })
            );
        };
        show(&shape.records, json!("live"), &live, None);
        let banks = match args.slots.is_empty() {
            true => vec![shape.records.clone()],
            false => args
                .slots
                .iter()
                .map(|slots| (0..shape.records.len()).map(|group| slots * groups.iter().filter(|&&of| of == group).count()).collect())
                .collect(),
        };
        for records in &banks {
            for (name, recency) in [("next read", EvictionRecency::NextRead), ("reuse on demand", EvictionRecency::Reuse)] {
                let replayed = replay_routing(records, &groups, shape.experts, &held, &reads, recency)?;
                show(records, json!(name), &by_step(&replayed.misses), None);
            }
            for &hits in &args.hits {
                for &most in &args.most {
                    let promoting = RoutingPromotions { budget: args.budget, most, hits };
                    let replayed = replay_routing_promotions(records, &groups, shape.experts, &held, &reads, promoting)?;
                    show(records, json!({ "hits": hits, "most": most }), &by_step(&replayed.misses), Some(&replayed.promotions));
                }
            }
        }
    }
    Ok(())
}

fn missed(step: &Value) -> Result<u64, String> {
    let layers = step["experts"].as_array().ok_or("an expert step without its experts")?;
    Ok(layers.iter().map(|layer| layer["missed"].as_array().map_or(0, |missed| missed.len() as u64)).sum())
}

fn means(counts: &[u64], windows: usize) -> Vec<f64> {
    counts
        .chunks(counts.len().div_ceil(windows.max(1)).max(1))
        .map(|window| (window.iter().sum::<u64>() as f64 / window.len() as f64 * 10.).round() / 10.)
        .collect()
}
