//! The same search runs in a blocking host task or a one-shot Linux worker.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

const MAX_SEARCH_FILE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SEARCH_MATCHES: usize = 1000;

#[derive(Debug, Serialize, Deserialize)]
pub enum SearchError {
    InvalidPolicy(String),
    InvalidResult,
    Cancelled,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Match {
    path: String,
    line: usize,
    text: String,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum SearchResult {
    Grep {
        matches: Vec<Match>,
        truncated: bool,
    },
    Glob {
        paths: Vec<String>,
        truncated: bool,
    },
}

fn build_walker(root: &Path) -> ignore::Walk {
    ignore::WalkBuilder::new(root)
        .follow_links(false)
        .hidden(true)
        .git_ignore(true)
        .git_exclude(true)
        .require_git(false)
        .same_file_system(true)
        .build()
}

pub fn search(
    name: &str,
    args: &Value,
    root: &Path,
    cancelled: impl Fn() -> bool,
    output_limit: usize,
) -> Result<SearchResult, SearchError> {
    // The launcher checks the absolute path against grants. WalkBuilder can
    // follow a symlink supplied as its starting point even with follow_links(false).
    let canonical = std::fs::canonicalize(root)
        .map_err(|_| SearchError::InvalidPolicy("search path does not exist".into()))?;
    if canonical != root {
        return Err(SearchError::InvalidPolicy(
            "symbolic links are not allowed in search paths".into(),
        ));
    }
    let pattern = args["pattern"].as_str().ok_or(SearchError::InvalidResult)?;
    let mut remaining = output_limit;
    let mut truncated = false;
    if name == "grep" {
        let mut items = Vec::new();
        let regex = regex::RegexBuilder::new(pattern)
            .case_insensitive(
                args.get("case_insensitive")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            )
            .build()
            .map_err(|error| SearchError::InvalidPolicy(format!("invalid regex: {error}")))?;
        let glob = match args
            .get("glob")
            .and_then(Value::as_str)
            .filter(|g| !g.is_empty())
        {
            Some(pattern) => Some(
                globset::GlobBuilder::new(pattern)
                    .build()
                    .map_err(|error| SearchError::InvalidPolicy(format!("invalid glob: {error}")))?
                    .compile_matcher(),
            ),
            None => None,
        };
        'outer: for entry in build_walker(root) {
            if cancelled() {
                return Err(SearchError::Cancelled);
            }
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_some_and(|kind| kind.is_file()) {
                continue;
            }
            let path = entry.path();
            if let Some(matcher) = &glob {
                let relative = path.strip_prefix(root).unwrap_or(path);
                let relative_string = relative.to_string_lossy().replace('\\', "/");
                let matches = if pattern.contains('/') {
                    matcher.is_match(relative_string.as_str())
                } else {
                    matcher.is_match(
                        path.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .as_ref(),
                    ) || matcher.is_match(relative_string.as_str())
                };
                if !matches {
                    continue;
                }
            }
            if entry
                .metadata()
                .ok()
                .is_some_and(|meta| meta.len() > MAX_SEARCH_FILE_BYTES)
            {
                continue;
            }
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            if bytes.contains(&0) {
                continue;
            }
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            for (index, line) in text.lines().enumerate() {
                if !regex.is_match(line) {
                    continue;
                }
                let text: String = line.chars().take(500).collect();
                let item = Match {
                    path: path.to_string_lossy().into_owned(),
                    line: index + 1,
                    text,
                };
                let size = serde_json::to_string(&item)
                    .map(|value| value.len() + 1)
                    .unwrap_or(0);
                if size > remaining || items.len() >= MAX_SEARCH_MATCHES {
                    truncated = true;
                    break 'outer;
                }
                remaining -= size;
                items.push(item);
            }
        }
        Ok(SearchResult::Grep {
            matches: items,
            truncated,
        })
    } else {
        let mut items = Vec::new();
        let glob = globset::GlobBuilder::new(pattern)
            .build()
            .map_err(|error| SearchError::InvalidPolicy(format!("invalid glob: {error}")))?
            .compile_matcher();
        let has_slash = pattern.contains('/');
        for entry in build_walker(root) {
            if cancelled() {
                return Err(SearchError::Cancelled);
            }
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_some_and(|kind| kind.is_file()) {
                continue;
            }
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap_or(path);
            let relative_string = relative.to_string_lossy().replace('\\', "/");
            let matches = if has_slash {
                glob.is_match(relative_string.as_str())
                    || glob.is_match(path.to_string_lossy().as_ref())
            } else {
                glob.is_match(
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .as_ref(),
                ) || glob.is_match(relative_string.as_str())
            };
            if !matches {
                continue;
            }
            let item = path.to_string_lossy().into_owned();
            let size = serde_json::to_string(&item).unwrap().len() + 1;
            if size > remaining || items.len() >= MAX_SEARCH_MATCHES {
                truncated = true;
                break;
            }
            remaining -= size;
            items.push(item);
        }
        Ok(SearchResult::Glob {
            paths: items,
            truncated,
        })
    }
}
