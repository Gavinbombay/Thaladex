use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphPathInfo {
    pub hop_distance: usize,
    pub incoming_edge_index: usize,
    pub graph_path: Vec<String>,
}

/// Undirected BFS from ordered seed pages over `(source, target, priority)` edges.
/// Returns shortest-path hop distance (>= 1), incoming edge index along the shortest path,
/// and the ordered page path from seed to target for every reachable non-seed node.
/// Lower `priority` values win ties at the same hop distance.
pub fn bfs_shortest_paths(
    edges: &[(&str, &str, u8)],
    ordered_seeds: &[&str],
) -> HashMap<String, GraphPathInfo> {
    if ordered_seeds.is_empty() || edges.is_empty() {
        return HashMap::new();
    }

    let mut adj: HashMap<&str, Vec<(&str, usize, u8)>> = HashMap::new();
    for (idx, &(u, v, prio)) in edges.iter().enumerate() {
        if u == v {
            continue;
        }
        adj.entry(u).or_default().push((v, idx, prio));
        adj.entry(v).or_default().push((u, idx, prio));
    }
    for nbrs in adj.values_mut() {
        nbrs.sort_by(|a, b| a.2.cmp(&b.2).then(a.0.cmp(b.0)).then(a.1.cmp(&b.1)));
    }

    let mut seed_set: HashSet<&str> = HashSet::new();
    let mut queue: VecDeque<(&str, usize)> = VecDeque::new();
    let mut paths: HashMap<&str, Vec<String>> = HashMap::new();
    for &seed in ordered_seeds {
        if seed_set.insert(seed) {
            paths.insert(seed, vec![seed.to_string()]);
            queue.push_back((seed, 0));
        }
    }

    let mut best: HashMap<&str, (usize, u8, usize)> = HashMap::new();

    while let Some((curr, dist)) = queue.pop_front() {
        let Some(curr_path) = paths.get(curr).cloned() else {
            continue;
        };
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
                    let mut next_path = curr_path.clone();
                    next_path.push(nbr.to_string());
                    best.insert(nbr, (next_dist, prio, edge_idx));
                    paths.insert(nbr, next_path);
                    queue.push_back((nbr, next_dist));
                }
                Some((existing_dist, existing_prio, _))
                    if next_dist == existing_dist && prio < existing_prio =>
                {
                    let mut next_path = curr_path.clone();
                    next_path.push(nbr.to_string());
                    best.insert(nbr, (next_dist, prio, edge_idx));
                    paths.insert(nbr, next_path);
                }
                _ => {}
            }
        }
    }

    best.into_iter()
        .filter_map(|(node, (hop_distance, _, incoming_edge_index))| {
            let graph_path = paths.remove(node)?;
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
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut nodes: Vec<&str> = Vec::new();
    let mut seen = HashSet::new();

    for (u, v) in edges {
        if seen.insert(u.as_str()) {
            nodes.push(u.as_str());
        }
        if seen.insert(v.as_str()) {
            nodes.push(v.as_str());
        }
        adj.entry(u.as_str()).or_default().push(v.as_str());
        adj.entry(v.as_str()).or_default().push(u.as_str());
    }
    for s in seeds.keys() {
        if seen.insert(s.as_str()) {
            nodes.push(s.as_str());
        }
    }

    let seed_sum: f64 = seeds.values().copied().filter(|v| *v > 0.0).sum();
    if seed_sum <= 0.0 {
        return HashMap::new();
    }

    let mut personalization: HashMap<&str, f64> = HashMap::new();
    for (k, v) in seeds {
        if *v > 0.0 {
            personalization.insert(k.as_str(), *v / seed_sum);
        }
    }

    let mut scores: HashMap<&str, f64> = personalization.clone();
    let d = damping.clamp(0.1, 0.99);

    for _ in 0..iterations.clamp(1, 50) {
        let mut next: HashMap<&str, f64> = HashMap::with_capacity(nodes.len());
        let mut dangling_mass = 0.0;
        for &u in &nodes {
            let s = scores.get(u).copied().unwrap_or(0.0);
            if s <= 0.0 {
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
}
