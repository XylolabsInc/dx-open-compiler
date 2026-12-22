// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Hands the commit to `dxcc --version`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    for var in ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"] {
        cmd.env_remove(var);
    }
    let out = cmd.arg("-C").arg(root).args(args).output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// The repository root, if it is a git checkout of its own. A source archive unpacked inside
/// another repository is not, and must not report that repository's commit.
fn checkout() -> Option<PathBuf> {
    let root = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR")?).join("../..").canonicalize().ok()?;
    let top = PathBuf::from(git(&root, &["rev-parse", "--show-toplevel"])?).canonicalize().ok()?;
    (top == root).then_some(root)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let mut commit = "unknown".to_owned();
    if let Some(root) = checkout() {
        if let Some(head) = git(&root, &["rev-parse", "HEAD"]).filter(|c| c.len() >= 12) {
            commit = head[..12].to_owned();
        }
        let branch = git(&root, &["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "logs/HEAD", "packed-refs"].into_iter().chain(branch.as_deref()) {
            if let Some(path) = git(&root, &["rev-parse", "--git-path", name]) {
                let path = root.join(path);
                if path.exists() {
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            }
        }
    }
    println!("cargo:rustc-env=DXCC_COMMIT={commit}");
}
