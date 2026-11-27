use std::collections::HashMap;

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
    let mut seen = std::collections::HashSet::new();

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
            ("x.md".into(), "y.md".into()),
        ];
        let mut seeds = HashMap::new();
        seeds.insert("a.md".into(), 1.0);
        let ranked = personalized_pagerank(&edges, &seeds, 0.85, 15);
        assert!(ranked.get("b.md").copied().unwrap_or(0.0) > ranked.get("c.md").copied().unwrap_or(0.0));
        assert!(ranked.get("c.md").copied().unwrap_or(0.0) > 0.0);
        assert_eq!(ranked.get("x.md").copied().unwrap_or(0.0), 0.0);
    }
}
