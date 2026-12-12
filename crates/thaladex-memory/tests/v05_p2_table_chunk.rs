#![forbid(unsafe_code)]

use thaladex_memory::chunk;

#[test]
fn p2_table_chunk_repeats_markdown_table_headers_and_avoids_mid_row_splits() {
    let mut doc = String::from("# Activity Log\n\n| Date | Discipline | Output | Notes |\n| --- | --- | --- | --- |\n");
    for i in 1..=20 {
        doc.push_str(&format!(
            "| 2026-01-{i:02} | Cycling | {} kj | steady aerobic session number {i} |\n",
            100 + i * 5
        ));
    }
    let chunks = chunk::split("activity.md", &doc, 40, 6).expect("split markdown table");
    assert!(chunks.len() >= 3, "expected >= 3 chunks, got {}", chunks.len());
    for (idx, ch) in chunks.iter().enumerate() {
        assert!(
            ch.text.contains("| Date | Discipline | Output | Notes |\n| --- | --- | --- | --- |"),
            "chunk {idx} missing repeated markdown table header:\n{}",
            ch.text
        );
        // Every data line inside the chunk must start and end with '|' (no mid-row split).
        for line in ch.text.lines() {
            let t = line.trim();
            if t.starts_with("| 2026-") {
                assert!(t.ends_with('|'), "mid-row split detected in chunk {idx}: {t}");
            }
        }
    }
}

#[test]
fn p2_table_chunk_repeats_tsv_headers_across_split_chunks() {
    let mut doc = String::from("Timestamp\tDiscipline\tInstructor\tOutput\tHeartrate\n");
    for i in 1..=25 {
        doc.push_str(&format!(
            "2026-02-{i:02}\tPowerZone\tCoach{i}\t{}\t{}\n",
            220 + i,
            145 + (i % 15)
        ));
    }
    let chunks = chunk::split("workouts.tsv", &doc, 30, 5).expect("split tsv table");
    assert!(chunks.len() >= 3, "expected >= 3 TSV chunks, got {}", chunks.len());
    for (idx, ch) in chunks.iter().enumerate() {
        assert!(
            ch.text.starts_with("Timestamp\tDiscipline\tInstructor\tOutput\tHeartrate\n"),
            "TSV chunk {idx} missing repeated header:\n{}",
            ch.text
        );
    }
}

#[test]
fn p2_table_chunk_preserves_non_table_prose_and_fenced_blocks() {
    let doc = "# Notes\n\nAlpha beta gamma delta epsilon.\n\n```\n| not | a | table |\n| --- | --- | --- |\n| inside | fence | block |\n```\n";
    let chunks = chunk::split("notes.md", doc, 100, 10).expect("split prose");
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].text.contains("Alpha beta gamma"));
    assert!(chunks[0].text.contains("| inside | fence | block |"));
}
