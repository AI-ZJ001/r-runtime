//! One request per worker. Bubblewrap and the launcher handle cancellation.
mod worker_setup;

use std::io::{self, Write};
use std::path::PathBuf;

fn main() -> io::Result<()> {
    let (name, _, limit) = worker_setup::configure()?;
    io::stderr().write_all(&[0])?;
    let (root, args): (PathBuf, serde_json::Value) = serde_json::from_reader(io::stdin().lock())?;
    let result = r_runtime_search::search(&name, &args, &root, || false, limit as usize);
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, &result)?;
    out.flush()
}
