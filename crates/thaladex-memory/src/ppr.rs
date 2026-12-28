use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub const DEFAULT_MAX_HOPS: usize = 6;
pub const DEFAULT_MAX_VISITED_NODES: usize = 4096;
pub const MAX_PPR_EDGES: usize = 100_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphPathInfo {
    pub hop_distance: usize,
    pub incoming_edge_index: usize,
    pub graph_path: Vec<String>,
}

fn reconstruct_path(
    target: &str,
    parent: &HashMap<&str, (&str, usize)>,
    seed_set: &HashSet<&str>,
    max_hops: usize,
) -> Option<Vec<String>> {
    let mut rev = Vec::with_capacity(max_hops.saturating_add(1));
    let mut curr = target;
    rev.push(curr.to_string());
    for _ in 0..max_hops {
        let &(prev, _) = parent.get(curr)?;
        rev.push(prev.to_string());
        if seed_set.contains(prev) {
            rev.reverse();
            return Some(rev);
        }
        curr = prev;
    }
    None
}

/// Undirected BFS from ordered seed pages over `(source, target, priority)` edges.
/// Uses parent pointers and bounded depth (`DEFAULT_MAX_HOPS`) and visited cap
/// (`DEFAULT_MAX_VISITED_NODES`) for O(V + E) time and memory.
pub fn bfs_shortest_paths(
    edges: &[(&str, &str, u8)],
    ordered_seeds: &[&str],
) -> HashMap<String, GraphPathInfo> {
    bfs_shortest_paths_bounded(
        edges,
        ordered_seeds,
        DEFAULT_MAX_HOPS,
        DEFAULT_MAX_VISITED_NODES,
    )
}

/// Bounded undirected BFS with explicit `max_hops` and `max_visited` limits.
pub fn bfs_shortest_paths_bounded(
    edges: &[(&str, &str, u8)],
    ordered_seeds: &[&str],
    max_hops: usize,
    max_visited: usize,
) -> HashMap<String, GraphPathInfo> {
    if ordered_seeds.is_empty() || edges.is_empty() || max_hops == 0 || max_visited == 0 {
        return HashMap::new();
    }

    let mut adj: HashMap<&str, Vec<(&str, usize, u8)>> = HashMap::new();
    for (idx, &(u, v, prio)) in edges.iter().take(MAX_PPR_EDGES).enumerate() {
        if u == v {
            continue;
        }
        adj.entry(u).or_default().push((v, idx, prio));
        adj.entry(v).or_default().push((u, idx, prio));
    }
    for nbrs in adj.values_mut() {
        // Deduplicate parallel edges to the same neighbor keeping lowest (priority, edge_idx).
        nbrs.sort_by(|a, b| a.0.cmp(b.0).then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
        nbrs.dedup_by(|a, b| a.0 == b.0);
        // Sort deterministically by (priority, neighbor, edge_idx) for BFS traversal.
        nbrs.sort_by(|a, b| a.2.cmp(&b.2).then(a.0.cmp(b.0)).then(a.1.cmp(&b.1)));
    }

    let mut seed_set: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<(&str, usize)> = VecDeque::new();
    for &seed in ordered_seeds {
        if seed_set.insert(seed) {
            queue.push_back((seed, 0));
        }
    }

    let mut best: HashMap<&str, (usize, u8)> = HashMap::new();
    let mut parent: HashMap<&str, (&str, usize)> = HashMap::new();

    while let Some((curr, dist)) = queue.pop_front() {
        if dist >= max_hops {
            continue;
        }
        let Some(nbrs) = adj.get(curr) else {
            continue;
        };
        let next_dist = dist + 1;
        for &(nbr, edge_idx, prio) in nbrs {
            if seed_set.contains(nbr) {
                continue;
            }
            match best.get(nbr).copied() {
                None => {
                    if best.len() >= max_visited {
                        continue;
                    }
                    best.insert(nbr, (next_dist, prio));
                    parent.insert(nbr, (curr, edge_idx));
                    if next_dist < max_hops {
                        queue.push_back((nbr, next_dist));
                    }
                }
                Some((existing_dist, existing_prio))
                    if next_dist == existing_dist && prio < existing_prio =>
                {
                    best.insert(nbr, (next_dist, prio));
                    parent.insert(nbr, (curr, edge_idx));
                }
                _ => {}
            }
        }
    }

    best.into_iter()
        .filter_map(|(node, (hop_distance, _))| {
            let &(_, incoming_edge_index) = parent.get(node)?;
            let graph_path = reconstruct_path(node, &parent, &seed_set, max_hops)?;
            Some((
                node.to_string(),
                GraphPathInfo {
                    hop_distance,
                    incoming_edge_index,
                    graph_path,
                },
            ))
        })
        .collect()
}

/// Pure-Rust Personalized PageRank (power iteration, no unsafe code).
/// Given undirected/directed edges and Stage-1 seed weights, returns
/// multi-hop associative scores for every reachable node in < 1 ms.
pub fn personalized_pagerank(
    edges: &[(String, String)],
    seeds: &HashMap<String, f64>,
    damping: f64,
    iterations: usize,
) -> HashMap<String, f64> {
    if seeds.is_empty() {
        return HashMap::new();
    }
    let mut sorted_seeds: Vec<(&str, f64)> = seeds
        .iter()
        .filter_map(|(k, &v)| (v.is_finite() && v > 0.0).then_some((k.as_str(), v)))
        .collect();
    if sorted_seeds.is_empty() {
        return HashMap::new();
    }
    sorted_seeds.sort_by(|a, b| a.0.cmp(b.0));

    let seed_sum: f64 = sorted_seeds.iter().map(|&(_, v)| v).sum();
    if !seed_sum.is_finite() || seed_sum <= 0.0 {
        return HashMap::new();
    }

    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut node_set: BTreeSet<&str> = BTreeSet::new();
    let mut edge_seen: HashSet<(&str, &str)> = HashSet::new();

    for (u, v) in edges.iter().take(MAX_PPR_EDGES) {
        if u == v {
            continue;
        }
        let pair = if u.as_str() <= v.as_str() {
            (u.as_str(), v.as_str())
        } else {
            (v.as_str(), u.as_str())
        };
        if !edge_seen.insert(pair) {
            continue;
        }
        node_set.insert(u.as_str());
        node_set.insert(v.as_str());
        adj.entry(u.as_str()).or_default().push(v.as_str());
        adj.entry(v.as_str()).or_default().push(u.as_str());
    }
    for nbrs in adj.values_mut() {
        nbrs.sort_unstable();
    }
    for &(s, _) in &sorted_seeds {
        node_set.insert(s);
    }
    let nodes: Vec<&str> = node_set.into_iter().collect();

    let mut personalization: BTreeMap<&str, f64> = BTreeMap::new();
    for &(k, v) in &sorted_seeds {
        personalization.insert(k, v / seed_sum);
    }

    let mut scores: BTreeMap<&str, f64> = personalization.clone();
    let d = if damping.is_finite() {
        damping.clamp(0.1, 0.99)
    } else {
        0.85
    };

    for _ in 0..iterations.clamp(1, 50) {
        let mut next: BTreeMap<&str, f64> = BTreeMap::new();
        let mut dangling_mass = 0.0;
        for &u in &nodes {
            let s = scores.get(u).copied().unwrap_or(0.0);
            if !s.is_finite() || s <= 0.0 {
                continue;
            }
            if let Some(nbrs) = adj.get(u)
                && !nbrs.is_empty()
            {
                let share = d * s / nbrs.len() as f64;
                for &v in nbrs {
                    *next.entry(v).or_insert(0.0) += share;
                }
            } else {
                dangling_mass += s;
            }
        }
        for (&u, &p) in &personalization {
            *next.entry(u).or_insert(0.0) += (1.0 - d + d * dangling_mass) * p;
        }
        scores = next;
    }

    scores
        .into_iter()
        .filter(|(_, v)| v.is_finite())
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppr_propagates_multi_hop_associative_mass() {
        let edges = vec![
            ("a.md".into(), "b.md".into()),
            ("b.md".into(), "c.md".into()),
            ("c.md".into(), "d.md".into()),
            ("x.md".into(), "y.md".into()),
        ];
        let mut seeds = HashMap::new();
        seeds.insert("a.md".into(), 1.0);
        let ranked = personalized_pagerank(&edges, &seeds, 0.85, 15);
        assert!(
            ranked.get("b.md").copied().unwrap_or(0.0)
                > ranked.get("c.md").copied().unwrap_or(0.0)
        );
        assert!(
            ranked.get("c.md").copied().unwrap_or(0.0)
                > ranked.get("d.md").copied().unwrap_or(0.0)
        );
        assert!(ranked.get("d.md").copied().unwrap_or(0.0) > 0.0);
        assert_eq!(ranked.get("x.md").copied().unwrap_or(0.0), 0.0);
    }

    #[test]
    fn bfs_shortest_paths_tracks_multi_hop_distances_and_edge_priority() {
        let edges = vec![
            ("a.md", "b.md", 2),
            ("b.md", "c.md", 2),
            ("c.md", "d.md", 2),
            ("s2.md", "b.md", 0),
            ("x.md", "y.md", 2),
        ];
        let paths = bfs_shortest_paths(&edges, &["a.md", "s2.md"]);
        assert!(!paths.contains_key("a.md"));
        assert!(!paths.contains_key("s2.md"));
        assert!(!paths.contains_key("x.md"));

        let b = paths.get("b.md").expect("b.md reachable");
        assert_eq!(b.hop_distance, 1);
        assert_eq!(b.incoming_edge_index, 3);
        assert_eq!(b.graph_path, vec!["s2.md", "b.md"]);

        let c = paths.get("c.md").expect("c.md reachable");
        assert_eq!(c.hop_distance, 2);
        assert_eq!(c.incoming_edge_index, 1);
        assert_eq!(c.graph_path, vec!["s2.md", "b.md", "c.md"]);

        let d = paths.get("d.md").expect("d.md reachable");
        assert_eq!(d.hop_distance, 3);
        assert_eq!(d.incoming_edge_index, 2);
        assert_eq!(d.graph_path, vec!["s2.md", "b.md", "c.md", "d.md"]);
    }

    #[test]
    fn bfs_enforces_max_hops_and_visited_node_caps() {
        let names: Vec<String> = (0..12).map(|i| format!("n{i}.md")).collect();
        let edges: Vec<(&str, &str, u8)> = names
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str(), 2))
            .collect();
        let paths = bfs_shortest_paths(&edges, &["n0.md"]);
        assert_eq!(paths.len(), DEFAULT_MAX_HOPS);
        assert!(paths.contains_key("n6.md"));
        assert_eq!(paths["n6.md"].hop_distance, 6);
        assert_eq!(paths["n6.md"].graph_path.len(), 7);
        assert!(!paths.contains_key("n7.md"));

        let capped = bfs_shortest_paths_bounded(&edges, &["n0.md"], 10, 3);
        assert_eq!(capped.len(), 3);
        assert!(capped.contains_key("n3.md"));
        assert!(!capped.contains_key("n4.md"));
    }

    #[test]
    fn ppr_handles_cycles_self_loops_duplicates_and_non_finite_inputs() {
        let edges = vec![
            ("a.md".into(), "a.md".into()),
            ("a.md".into(), "b.md".into()),
            ("a.md".into(), "b.md".into()),
            ("b.md".into(), "a.md".into()),
            ("b.md".into(), "c.md".into()),
            ("c.md".into(), "a.md".into()),
        ];
        let mut seeds = HashMap::new();
        seeds.insert("a.md".into(), 1.0);
        seeds.insert("bad_nan.md".into(), f64::NAN);
        seeds.insert("bad_inf.md".into(), f64::INFINITY);

        let ranked_nan_damp = personalized_pagerank(&edges, &seeds, f64::NAN, 15);
        assert!(ranked_nan_damp.values().all(|v| v.is_finite() && *v >= 0.0));
        assert!(ranked_nan_damp.get("b.md").copied().unwrap_or(0.0) > 0.0);
        assert!(ranked_nan_damp.get("c.md").copied().unwrap_or(0.0) > 0.0);
        assert!(!ranked_nan_damp.contains_key("bad_nan.md"));
        assert!(!ranked_nan_damp.contains_key("bad_inf.md"));

        let mut all_bad = HashMap::new();
        all_bad.insert("a.md".into(), f64::NAN);
        all_bad.insert("b.md".into(), f64::INFINITY);
        assert!(personalized_pagerank(&edges, &all_bad, f64::INFINITY, 15).is_empty());
    }
}
