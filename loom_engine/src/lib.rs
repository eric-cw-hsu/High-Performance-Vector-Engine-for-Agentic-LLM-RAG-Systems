#![feature(portable_simd)]

pub mod core;
pub mod engine;
pub mod ffi;
pub mod graph;
pub mod storage;

#[cfg(test)]
mod comprehensive_tests {
    use super::engine::HnswEngine;
    use super::graph::HnswGraph;

    // =========================================================================
    // 1. Storage and Graph Baseline Test (Continuous Padding & Slice Truncation)
    // =========================================================================
    #[test]
    fn test_storage_and_graph_sentinel_invariants() {
        let max_neighbors = 4;
        let mut graph = HnswGraph::new(max_neighbors, 2);

        let lvl_0 = graph.insert_node_topology(0);
        let lvl_1 = graph.insert_node_topology(1);

        assert!(lvl_0 <= 2);
        assert!(lvl_1 <= 2);

        // Verify that fresh nodes are pre-padded with usize::MAX sentinels completely
        let fresh_neighbors = graph.get_neighbors(0, 1);
        assert!(
            fresh_neighbors.is_empty(),
            "Fresh node slot must safely truncate to empty slice"
        );

        // Establish connection links manually to test layout mutation
        graph.add_directional_edge(0, 0, 99);
        graph.add_directional_edge(0, 0, 88);

        let active_neighbors = graph.get_neighbors(0, 0);
        // Invariant target check: must yield valid integer slices without heap copies
        assert_eq!(
            active_neighbors,
            &[99, 88],
            "Should parse sequential neighbors precisely and slice trailing MAX values"
        );
    }

    // =========================================================================
    // Graph Sentinel Invariants and Truncation Verification
    // =========================================================================
    #[test]
    fn test_graph_sentinel_truncation() {
        let max_neighbors = 4;
        let mut engine = HnswEngine::new(8, max_neighbors, 0);

        engine.insert(&vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // ID 0

        // Invariant check: Node 1 is not ingested yet, its slots must yield empty slice window
        let fresh_neighbors = engine.graph.get_neighbors(0, 1);
        assert!(
            fresh_neighbors.is_empty(),
            "Unconnected node neighbors must yield an empty slice window"
        );

        // Now commit node 1, which will establish bidirectional connection with node 0
        engine.insert(&vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // ID 1

        // Manually introduce custom linking markers onto node 0 to test padding boundaries
        engine.graph.add_directional_edge(0, 0, 99);
        engine.graph.add_directional_edge(0, 0, 88);

        let active_neighbors = engine.graph.get_neighbors(0, 0);
        // Node 0 now contains: [1 (from insertion), 99, 88]
        assert_eq!(
            active_neighbors,
            &[1, 99, 88],
            "Should return explicit neighbors, discarding trailing MAX values"
        );
    }

    // =========================================================================
    // 2. 1-to-Many SIMD Memory Flattening and Distance Verification
    // =========================================================================
    #[test]
    fn test_engine_simd_matrix_distance_mapping() {
        let dim = 8; // Aligning perfectly with f32x8 lanes constraint

        // Perfect aligned base vectors representing strict geometric identities
        let query = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let target_orthogonal = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // Cosine = 0.0 -> Dist = 1.0

        let mut results = [0.0f32; 1];
        crate::core::compute_cosine_similarity_1_to_many(
            &query,
            &target_orthogonal,
            dim,
            &mut results,
        );

        let calculated_dist = 1.0 - results[0];
        assert!(
            (calculated_dist - 1.0).abs() < f32::EPSILON,
            "Orthogonal vector cosine distance mapping must equal 1.0 exactly"
        );
    }

    // =========================================================================
    // 3. Greedy Routing Infinite Loop Fuse Guardrail Test
    // =========================================================================
    #[test]
    fn test_greedy_routing_loop_limit_guardrail() {
        let dim = 8;
        let mut engine = HnswEngine::new(dim, 4, 3);

        // Ingest dummy matching dimensions to register valid coordinates inside storage buffer
        let placeholder = vec![0.5f32; dim];
        engine.insert(&placeholder); // Node 0
        engine.insert(&placeholder); // Node 1

        // Forceful creation of a malicious circular infinite topological ring manually via graph primitives
        // Routing sequence pathing: Node 0 -> Node 1 -> Node 0 -> Node 1 endlessly
        unsafe {
            let engine_ptr = &engine as *const HnswEngine as *mut HnswEngine;
            let graph_ref = &mut (*engine_ptr).graph;

            graph_ref.add_directional_edge(0, 0, 1);
            graph_ref.add_directional_edge(0, 1, 0);
        }

        // Trigger layer router scan. If our loop_limit insurance fuse is missing, this invocation hangs CPU forever.
        // It must safely exit within 50 cycles due to structural fuse termination boundaries.
        let target_query = vec![0.5f32; dim];
        let final_landmark = engine.search_single_layer_closest(0, &target_query, 0);

        // Assert survival: execution didn't lock thread pipeline up, code escaped ring loop seamlessly
        assert!(final_landmark == 0 || final_landmark == 1);
    }

    // =========================================================================
    // 4. Diversity (Heuristic) Neighbour Selection Verification
    // =========================================================================
    // The HNSW heuristic must NOT simply keep the M closest candidates — it must keep a spatially
    // DIVERSE set, dropping a candidate that is "shadowed" (closer to an already-selected neighbour
    // than to the reference). This diversity is what preserves long-range navigability at scale.
    #[test]
    fn test_diversity_neighbor_selection() {
        let dim = 8;
        let mut engine = HnswEngine::new(dim, 2, 0);

        // Reference direction (what neighbours are scored against).
        let reference = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        // a1 and a2 point in nearly the SAME direction (a tiny tilt off the reference). a2 is
        // slightly further and almost collinear with a1, so it is redundant given a1.
        let a1 = vec![1.0, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let a2 = vec![1.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // b points in a clearly DIFFERENT direction (third axis) and is further from the reference
        // than either a-vector, but covers a new direction.
        let b = vec![1.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0];

        let id_a1 = engine.insert(&a1); // ID 0
        let id_a2 = engine.insert(&a2); // ID 1
        let id_b = engine.insert(&b); // ID 2

        // Distance to reference orders them a1 < a2 << b. A naive "keep M closest" would pick
        // {a1, a2}; the diversity heuristic must instead pick {a1, b}, rejecting the redundant a2.
        let selected = engine.select_diverse_for_test(&reference, &[id_a1, id_a2, id_b], 2);

        assert!(
            selected.contains(&id_a1),
            "must keep the closest candidate a1"
        );
        assert!(
            selected.contains(&id_b),
            "must keep the diverse, differently-directed candidate b"
        );
        assert!(
            !selected.contains(&id_a2),
            "must drop a2: it is shadowed by a1 (nearly collinear), not spatially diverse"
        );

        // Even with room for all three, the redundant a2 must still be rejected by the heuristic.
        let selected_all = engine.select_diverse_for_test(&reference, &[id_a1, id_a2, id_b], 3);
        assert!(
            !selected_all.contains(&id_a2),
            "a2 stays rejected as redundant even when slots are available"
        );
    }

    // =========================================================================
    // 5. End-to-end recall: entry-point promotion must NOT orphan the graph.
    // =========================================================================
    // This is the regression guard for the self-loop bug: when a later insert is promoted to the
    // top level it must still link into the existing graph, and every earlier node must remain
    // reachable via search. We insert distinct axis-aligned vectors and require an exact-match query
    // to return the corresponding node as the single nearest neighbour.
    #[test]
    fn test_search_recall_after_entry_point_promotion() {
        let dim = 8;
        // A non-trivial multi-level topology so the random level generator promotes entry points.
        let mut engine = HnswEngine::new(dim, 8, 4);

        // 8 orthogonal unit vectors — each is its own nearest neighbour by a wide margin.
        let mut ids = Vec::new();
        for axis in 0..dim {
            let mut v = vec![0.0f32; dim];
            v[axis] = 1.0;
            ids.push(engine.insert(&v));
        }

        // Every node must be exactly recoverable by querying its own vector.
        for axis in 0..dim {
            let mut q = vec![0.0f32; dim];
            q[axis] = 1.0;
            let hits = engine.search(&q, 1);
            assert_eq!(hits.len(), 1, "search must return a result");
            assert_eq!(
                hits[0].0, ids[axis],
                "exact-match query for axis {axis} must return its own node (graph not orphaned)"
            );
            assert!(
                hits[0].1 < 1e-4,
                "self-distance must be ~0, got {}",
                hits[0].1
            );
        }

        // k > 1 must come back sorted ascending by distance.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = engine.search(&q, 3);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, ids[0]);
        for w in hits.windows(2) {
            assert!(
                w[0].1 <= w[1].1,
                "results must be sorted by ascending distance"
            );
        }
    }

    // Empty index must answer queries gracefully rather than panicking.
    #[test]
    fn test_search_on_empty_index() {
        let engine = HnswEngine::new(8, 8, 2);
        let q = vec![0.0f32; 8];
        assert!(engine.search(&q, 5).is_empty());
        assert!(engine.search_exact(&q, 5).is_empty());
    }

    // =========================================================================
    // 6. Brute-force baseline correctness, and ANN/exact agreement.
    // =========================================================================
    #[test]
    fn test_exact_search_baseline_and_ann_agreement() {
        let dim = 8;
        let mut engine = HnswEngine::new(dim, 8, 4);

        // A small spread of vectors clustered around the first axis at varying angles.
        let offsets = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0];
        let mut ids = Vec::new();
        for &o in offsets.iter() {
            let mut v = vec![0.0f32; dim];
            v[0] = 1.0;
            v[1] = o;
            ids.push(engine.insert(&v));
        }

        // Ground truth: querying [1, 0, ...] ranks candidates by increasing second-axis offset.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;

        let exact = engine.search_exact(&q, offsets.len());
        assert_eq!(exact.len(), offsets.len());
        // Closest must be the smallest-offset vector (id 0), sorted ascending by distance.
        assert_eq!(exact[0].0, ids[0]);
        for w in exact.windows(2) {
            assert!(w[0].1 <= w[1].1, "exact results must be sorted ascending");
        }

        // The approximate search must recover the same true top-1 on this easy layout.
        let ann = engine.search(&q, 3);
        assert_eq!(ann[0].0, exact[0].0, "ANN top-1 must match brute-force top-1");
    }

    // =========================================================================
    // 7. ANN recall vs brute-force ground truth on a clustered corpus.
    // =========================================================================
    // Guards the whole construction path (especially the diversity neighbor heuristic): on
    // well-separated clusters the approximate search must agree with exact brute force on the vast
    // majority of the top-k. Deterministic seed → stable, non-flaky.
    #[test]
    fn test_ann_recall_matches_bruteforce_on_clusters() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use std::collections::HashSet;

        const DIM: usize = 128;
        const N_CLUSTERS: usize = 16;
        const N: usize = 800;
        const QUERIES: usize = 50;
        const K: usize = 10;

        let mut rng = StdRng::seed_from_u64(123);

        // Well-separated clusters: each centered on a distinct coordinate axis.
        let centers: Vec<Vec<f32>> = (0..N_CLUSTERS)
            .map(|c| {
                let mut v = vec![0.0f32; DIM];
                v[c] = 1.0;
                v
            })
            .collect();
        let sample = |rng: &mut StdRng| {
            let c = &centers[rng.gen_range(0..N_CLUSTERS)];
            let mut v = vec![0.0f32; DIM];
            for i in 0..DIM {
                v[i] = c[i] + rng.gen_range(-0.02..0.02);
            }
            v
        };

        let mut engine = HnswEngine::new(DIM, 16, 4);
        for _ in 0..N {
            let v = sample(&mut rng);
            engine.insert(&v);
        }

        let mut hits = 0usize;
        let mut total = 0usize;
        for _ in 0..QUERIES {
            let q = sample(&mut rng);
            let exact: HashSet<usize> =
                engine.search_exact(&q, K).into_iter().map(|(id, _)| id).collect();
            for (id, _) in engine.search(&q, K) {
                if exact.contains(&id) {
                    hits += 1;
                }
            }
            total += exact.len();
        }

        let recall = hits as f64 / total as f64;
        assert!(
            recall >= 0.90,
            "ANN recall@{} vs brute force should be >= 0.90 on separable clusters, got {:.3}",
            K,
            recall
        );
    }
}
