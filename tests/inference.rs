use std::io::Write;
use std::process::{Command, Stdio};

fn runner() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dirtcheapsmart"));
    cmd.args(["--device", "cpu"]);
    if let Some(path) = std::env::var_os("DCS_TEST_MODEL") {
        cmd.arg("--model").arg(path);
    }
    cmd
}

#[test]
fn rejects_zero_context_before_loading_weights() {
    let output = runner().args(["--context", "0"]).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--context"));
}

#[test]
#[ignore = "requires the released Qwen3.5 GGUF"]
fn chat_decodes_across_batches_and_resets() {
    let mut child = runner()
        .args(["--tokens", "8", "--context", "512"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(
        input,
        "{}\nWhat is 2+2?\n/reset\nSay hello!\n/quit",
        "Hello ".repeat(310)
    )
    .unwrap();
    drop(input);
    let output = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{log}");
    assert!(!log.contains("Not enough context"), "{log}");
    let replies = String::from_utf8(output.stdout).unwrap();
    assert!(
        replies.lines().filter(|s| !s.trim().is_empty()).count() >= 3,
        "{replies:?}"
    );
}
