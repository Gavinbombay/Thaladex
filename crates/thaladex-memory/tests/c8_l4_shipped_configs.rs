#![forbid(unsafe_code)]

//! Parse every shipped configs/*.toml and deploy/*.toml.example through Config::load.

use std::path::{Path, PathBuf};

use thaladex_memory::config::Config;
use walkdir::WalkDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn collect_toml_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    for entry in WalkDir::new(dir)
        .min_depth(1)
        .max_depth(1)
        .into_iter()
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "toml")
            || path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with(".toml.example"))
        {
            out.push(path.to_path_buf());
        }
    }
}

#[test]
fn shipped_configs_and_deploy_examples_parse() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_toml_files(&root.join("configs"), &mut files);
    collect_toml_files(&root.join("deploy"), &mut files);
    assert!(!files.is_empty(), "expected shipped TOML files under configs/ and deploy/");
    files.sort();
    for path in files {
        let cfg = Config::load(&path).unwrap_or_else(|err| {
            panic!("Config::load failed for {}: {err:#}", path.display())
        });
        assert!(
            cfg.bind.ip().is_loopback(),
            "{} bind must stay loopback-only, got {}",
            path.display(),
            cfg.bind
        );
    }
}