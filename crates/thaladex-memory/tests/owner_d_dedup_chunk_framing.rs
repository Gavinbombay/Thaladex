use thaladex_memory::rerank::has_distinct_discriminator;

#[test]
fn chunk_framing_and_boundary_fragments_do_not_veto_near_identical_interior() {
    let a = concat!(
        "[Chunk 29/46] Vol. 1 Released on: 2016-04-24\n",
        "8:28\n",
        "Track Alpha Official music video\n",
        "channel-a 80M views\n",
        "2:06\n",
        "Track Beta\n",
        "channel-b 31M views\n",
        "6:29\n",
        "Track Gamma partial"
    );
    let b = concat!(
        "[Chunk 35/46] rro group released on: 2016-04-24\n",
        "8:28\n",
        "Track Alpha Official music video\n",
        "channel-a 80M views\n",
        "2:06\n",
        "Track Beta\n",
        "channel-b 31M views\n",
        "6:29\n",
        "Track Gamma Official music video"
    );
    assert!(
        !has_distinct_discriminator(a, b),
        "chunk index framing and truncated edge fragments must not veto dedup"
    );
}

#[test]
fn genuine_interior_numeric_difference_still_vetoes_chunked_dedup() {
    let a = concat!(
        "[Chunk 2/10] intro tail 1\n",
        "8:28\n",
        "Track Alpha Official music video\n",
        "channel-a 80M views\n",
        "outro head"
    );
    let b = concat!(
        "[Chunk 5/10] intro tail 2\n",
        "9:15\n",
        "Track Alpha Official music video\n",
        "channel-a 80M views\n",
        "outro head"
    );
    assert!(
        has_distinct_discriminator(a, b),
        "distinct interior duration must still veto dedup"
    );
}

#[test]
fn non_chunked_first_line_numeric_and_speaker_diffs_still_veto() {
    assert!(has_distinct_discriminator(
        "Budget limit is $500.\nSecond line unchanged.\nThird line unchanged.",
        "Budget limit is $600.\nSecond line unchanged.\nThird line unchanged."
    ));
    assert!(has_distinct_discriminator(
        "Alice: meet at noon tomorrow.",
        "Bob: meet at noon tomorrow."
    ));
    assert!(has_distinct_discriminator(
        "user: keep retries enabled.",
        "assistant: keep retries enabled."
    ));
}
