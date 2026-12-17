//! stdin: {"note": "<id>", "ops": [{"type": "CreateInk", "page": 1, "value": {...}}]}
//! stdout: {"ids": ["site:timestamp", ...]} in the order of the ops. `page` (1-based) is resolved to the page's id.

use std::io::Read;

use nb_domain::{Client, EditSession, ids};
use serde_json::{Value, json};

const CHUNK: usize = 100;

async fn run() -> Result<Value, Box<dyn std::error::Error>> {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let req: Value = serde_json::from_str(&input)?;
    let note = req["note"].as_str().ok_or("missing note id")?;
    let specs = req["ops"].as_array().ok_or("missing ops")?;

    let creds = nb_api::auth::require_credentials()?;
    let client = Client::new(nb_api::Http::new(creds.token)?);
    let mut session = EditSession::open(&client, note).await?;
    // resolve every page before the first write: a bad page number must not leave the note half written
    let mut ops = Vec::with_capacity(specs.len());
    for spec in specs {
        let kind = spec["type"].as_str().ok_or("op without type")?;
        let mut value = spec["value"].clone();
        if let Some(page) = spec["page"].as_u64() {
            value["page"] = ids::seqd(session.state.page(page as usize)?.id);
        }
        ops.push(session.op(kind, value));
    }
    let mut done = Vec::with_capacity(ops.len());
    for chunk in ops.chunks(CHUNK) {
        if let Err(e) = session.append(chunk.to_vec()).await {
            return Ok(json!({"ids": done, "error": e.to_string()}));
        }
        done.extend(chunk.iter().map(|o| format!("{}:{}", o["id"]["site"], o["id"]["timestamp"])));
    }
    Ok(json!({"ids": done}))
}

#[tokio::main]
async fn main() {
    match run().await {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
