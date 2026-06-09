use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use crate::core::compute_cosine_similarity_1_to_many;
use crate::graph::HnswGraph;
use crate::storage::VectorStorage;

/// A node paired with its cosine distance to the active query, ordered by distance.
/// `f32` is not `Ord`, so we provide a total ordering via `total_cmp` to use it in heaps.
#[derive(Copy, Clone)]
struct Scored {
    dist: f32,
    id: usize,
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for Scored {}
impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Scored {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist.total_cmp(&other.dist)
    }
}

pub struct HnswEngine {
    pub(crate) storage: VectorStorage,
    pub(crate) graph: HnswGraph,
    /// Size of the dynamic candidate list explored per layer during insertion and querying.
    /// Larger values trade build/search time for higher recall.
    ef_construction: usize,
}

impl HnswEngine {
    pub fn new(dimension: usize, max_neighbors: usize, max_level: usize) -> Self {
        Self {
            storage: VectorStorage::new(dimension),
            graph: HnswGraph::new(max_neighbors, max_level),
            // Default beam width. Tuned empirically (see examples/rag_report.rs): ~64 keeps
            // recall@10 above 0.98 up to 50k vectors, where a narrower beam degrades badly at scale.
            ef_construction: (max_neighbors * 4).max(64),
        }
    }

    /// Overrides the candidate-list width used during insertion and search.
    pub fn set_ef_construction(&mut self, ef: usize) {
        self.ef_construction = ef.max(1);
    }

    /// Number of vectors currently indexed.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.storage.count()
    }

    /// Whether the index holds no vectors yet.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.storage.count() == 0
    }

    /// Configured embedding dimension this index accepts.
    #[inline(always)]
    pub fn dimension(&self) -> usize {
        self.storage.dimension()
    }

    pub fn insert(&mut self, vector: &[f32]) -> usize {
        let new_node_id = self.storage.append(vector);

        // CRITICAL: capture the routing state BEFORE topology mutation, because
        // `insert_node_topology` may promote this brand-new node to be the entry point. If we read
        // the entry point afterwards we would route from (and link to) the new node itself, creating
        // self-loops and orphaning the entire pre-existing graph.
        let prev_entry = self.graph.entry_node_id();
        let prev_highest = self.graph.current_highest_level();

        let assigned_level = self.graph.insert_node_topology(new_node_id);

        // First node ever inserted: nothing to connect to.
        let mut entry_point_id = match prev_entry {
            Some(id) => id,
            None => return new_node_id,
        };

        let max_neighbors = self.graph.max_neighbors();

        // Phase 2: High-Altitude Descent — greedily fall through the layers above our insertion
        // level using the previous entry point as the start. Empty when assigned_level >= prev_highest.
        for level in (assigned_level + 1..=prev_highest).rev() {
            entry_point_id = self.search_single_layer_closest(level, vector, entry_point_id);
        }

        // Phase 3 & 4: Multi-Layer Linkage. At each layer find the ef nearest candidates, link the
        // new node to the M closest, and add pruned reverse edges.
        for level in (0..=assigned_level).rev() {
            let candidates = self.search_layer(level, vector, entry_point_id, self.ef_construction);

            // Carry the closest discovered node down as the entry point for the next (lower) layer.
            if let Some(closest) = candidates.first() {
                entry_point_id = closest.id;
            }

            // Select a DIVERSE set of M neighbours (not merely the M closest) so the new node keeps
            // long-range links and the graph stays navigable at scale.
            let selected = self.select_neighbors_heuristic(&candidates, max_neighbors);

            for &neighbor_id in &selected {
                if neighbor_id == new_node_id {
                    continue;
                }

                // 1. New node connects to the discovered landmark.
                self.graph
                    .add_directional_edge(level, new_node_id, neighbor_id);

                // 2. Landmark attempts reverse linkage back to the new node.
                let historical_neighbors = self.graph.get_neighbors(level, neighbor_id);
                if historical_neighbors.len() < max_neighbors {
                    self.graph
                        .add_directional_edge(level, neighbor_id, new_node_id);
                } else {
                    // Slots saturated: re-select the landmark's neighbours (existing set plus the
                    // newcomer) with the same diversity heuristic.
                    self.prune_and_overwrite_saturated_node(level, neighbor_id, new_node_id);
                }
            }
        }

        new_node_id
    }

    /// Public k-nearest-neighbour query. Returns up to `k` `(node_id, cosine_distance)` pairs sorted
    /// by ascending distance (closest first).
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        if k == 0 {
            return Vec::new();
        }
        let mut entry_point_id = match self.graph.entry_node_id() {
            Some(id) => id,
            None => return Vec::new(),
        };

        // Greedy descent through the upper layers (ef = 1 by construction).
        let top = self.graph.current_highest_level();
        for level in (1..=top).rev() {
            entry_point_id = self.search_single_layer_closest(level, query, entry_point_id);
        }

        // Wide search on the base layer.
        let ef = k.max(self.ef_construction);
        let mut found = self.search_layer(0, query, entry_point_id, ef);
        found.truncate(k);
        found.into_iter().map(|s| (s.id, s.dist)).collect()
    }

    /// Exhaustive brute-force k-NN over every stored vector. This bypasses the graph entirely and
    /// always returns the true nearest neighbours, making it the ground-truth baseline for measuring
    /// the recall of the approximate [`search`](Self::search). One SIMD batch pass over the flattened
    /// buffer scores the whole database in a single zero-copy sweep.
    pub fn search_exact(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let count = self.storage.count();
        if k == 0 || count == 0 {
            return Vec::new();
        }

        let mut sim_scores = vec![0.0f32; count];
        compute_cosine_similarity_1_to_many(
            query,
            self.storage.as_flattened_buffer(),
            self.storage.dimension(),
            &mut sim_scores,
        );

        let mut ranked: Vec<Scored> = (0..count)
            .map(|id| Scored {
                dist: 1.0 - sim_scores[id],
                id,
            })
            .collect();
        ranked.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        ranked.truncate(k);
        ranked.into_iter().map(|s| (s.id, s.dist)).collect()
    }

    /// Explores a single layer with a dynamic candidate list of width `ef`, returning the nearest
    /// nodes found (sorted ascending by distance). This is the proper HNSW beam search.
    fn search_layer(&self, level: usize, query: &[f32], entry: usize, ef: usize) -> Vec<Scored> {
        let dim = self.storage.dimension();

        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(entry);

        let entry_scored = Scored {
            dist: self.calculate_distance_score(query, entry),
            id: entry,
        };

        // `candidates` is a min-heap (closest first) of nodes still to expand.
        // `results` is a max-heap (furthest first) holding the best `ef` nodes seen so far.
        let mut candidates: BinaryHeap<Reverse<Scored>> = BinaryHeap::new();
        let mut results: BinaryHeap<Scored> = BinaryHeap::new();
        candidates.push(Reverse(entry_scored));
        results.push(entry_scored);

        while let Some(Reverse(current)) = candidates.pop() {
            // Safe: results always holds at least the entry node.
            let furthest = *results.peek().unwrap();
            if current.dist > furthest.dist && results.len() >= ef {
                break;
            }

            let neighbors = self.graph.get_neighbors(level, current.id);
            if neighbors.is_empty() {
                continue;
            }

            // Gather the not-yet-visited neighbors into a contiguous block for batch SIMD scoring.
            let mut ids = Vec::with_capacity(neighbors.len());
            let mut coords = Vec::with_capacity(neighbors.len() * dim);
            for &neighbor_id in neighbors {
                if visited.insert(neighbor_id) {
                    ids.push(neighbor_id);
                    coords.extend_from_slice(self.storage.get(neighbor_id));
                }
            }
            if ids.is_empty() {
                continue;
            }

            let mut sim_scores = vec![0.0f32; ids.len()];
            compute_cosine_similarity_1_to_many(query, &coords, dim, &mut sim_scores);

            for idx in 0..ids.len() {
                let dist = 1.0 - sim_scores[idx];
                let furthest = *results.peek().unwrap();
                if results.len() < ef || dist < furthest.dist {
                    let scored = Scored {
                        dist,
                        id: ids[idx],
                    };
                    candidates.push(Reverse(scored));
                    results.push(scored);
                    if results.len() > ef {
                        results.pop(); // evict the current furthest
                    }
                }
            }
        }

        let mut out = results.into_vec();
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        out
    }

    pub(crate) fn search_single_layer_closest(
        &self,
        level: usize,
        query: &[f32],
        start_node: usize,
    ) -> usize {
        let mut current_best_id = start_node;
        let mut current_best_dist = self.calculate_distance_score(query, start_node);
        let mut changed = true;

        // Greedy descent strictly decreases the distance each hop, so it cannot cycle; this fuse is
        // a defensive bound against pathological equal-distance rings and never truncates a real walk.
        let loop_limit = self.storage.count() + 1;
        let mut iterations = 0;

        while changed {
            iterations += 1;
            if iterations > loop_limit {
                break;
            }

            changed = false;
            let neighbors = self.graph.get_neighbors(level, current_best_id);
            if neighbors.is_empty() {
                break;
            }

            let mut candidate_ids = Vec::with_capacity(neighbors.len());
            let mut continuous_coords =
                Vec::with_capacity(neighbors.len() * self.storage.dimension());

            for &neighbor_id in neighbors {
                candidate_ids.push(neighbor_id);
                continuous_coords.extend_from_slice(self.storage.get(neighbor_id));
            }

            let mut sim_scores = vec![0.0f32; candidate_ids.len()];
            compute_cosine_similarity_1_to_many(
                query,
                &continuous_coords,
                self.storage.dimension(),
                &mut sim_scores,
            );

            for idx in 0..candidate_ids.len() {
                let dist_score = 1.0 - sim_scores[idx];
                if dist_score < current_best_dist {
                    current_best_dist = dist_score;
                    current_best_id = candidate_ids[idx];
                    changed = true;
                }
            }
        }

        current_best_id
    }

    /// HNSW heuristic neighbour selection (Malkov & Yashunin, Algorithm 4).
    ///
    /// Given candidates sorted ascending by distance to the reference point, greedily keep a
    /// candidate only if it is closer to the reference than to any already-selected neighbour. This
    /// rejects candidates "shadowed" by a closer chosen neighbour, yielding a spatially diverse set
    /// that preserves long-range links — the key to navigability — instead of a tight cluster of the
    /// M nearest points.
    fn select_neighbors_heuristic(&self, candidates: &[Scored], m: usize) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(m);
        for cand in candidates {
            if selected.len() >= m {
                break;
            }
            let cand_vec = self.storage.get(cand.id);
            let mut keep = true;
            for &chosen in &selected {
                // If the candidate sits closer to an already-chosen neighbour than to the reference,
                // that neighbour already covers this direction — skip it to retain diversity.
                if self.calculate_distance_score(cand_vec, chosen) < cand.dist {
                    keep = false;
                    break;
                }
            }
            if keep {
                selected.push(cand.id);
            }
        }
        selected
    }

    /// Re-derives a saturated node's neighbour set from (its current neighbours + the newcomer)
    /// using the diversity heuristic, then writes the result back, padding freed slots.
    fn prune_and_overwrite_saturated_node(
        &mut self,
        level: usize,
        host_node_id: usize,
        incoming_visitor_id: usize,
    ) {
        // Collect candidate ids (owned, so we can mutate the graph afterwards).
        let mut candidate_ids: Vec<usize> = self.graph.get_neighbors(level, host_node_id).to_vec();
        candidate_ids.push(incoming_visitor_id);

        // Score every candidate by its distance to the host, then sort ascending.
        let host_vec = self.storage.get(host_node_id).to_vec();
        let mut scored: Vec<Scored> = candidate_ids
            .iter()
            .map(|&id| Scored {
                dist: self.calculate_distance_score(&host_vec, id),
                id,
            })
            .collect();
        scored.sort_by(|a, b| a.dist.total_cmp(&b.dist));

        let selected = self.select_neighbors_heuristic(&scored, self.graph.max_neighbors());
        self.graph.set_neighbors(level, host_node_id, &selected);
    }

    /// Test-only hook: score the given candidate node ids by distance to `reference`, sort them,
    /// and run the diversity heuristic. Keeps the private `Scored` type out of the public surface.
    #[cfg(test)]
    pub(crate) fn select_diverse_for_test(
        &self,
        reference: &[f32],
        candidate_ids: &[usize],
        m: usize,
    ) -> Vec<usize> {
        let mut scored: Vec<Scored> = candidate_ids
            .iter()
            .map(|&id| Scored {
                dist: self.calculate_distance_score(reference, id),
                id,
            })
            .collect();
        scored.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        self.select_neighbors_heuristic(&scored, m)
    }

    #[inline(always)]
    fn calculate_distance_score(&self, query: &[f32], target_node_id: usize) -> f32 {
        let target_vector = self.storage.get(target_node_id);
        let mut res = [0.0f32; 1];
        compute_cosine_similarity_1_to_many(
            query,
            target_vector,
            self.storage.dimension(),
            &mut res,
        );
        1.0 - res[0]
    }
}
