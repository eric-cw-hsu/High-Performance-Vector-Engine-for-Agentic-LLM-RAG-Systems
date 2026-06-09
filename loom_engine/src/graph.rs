use rand::Rng;

pub struct HnswGraph {
    max_neighbors: usize,
    max_level: usize,
    current_highest_level: usize,
    entry_node_id: Option<usize>,
    layers: Vec<Vec<usize>>,
}

impl HnswGraph {
    pub fn new(max_neighbors: usize, max_level: usize) -> Self {
        let mut layers = Vec::with_capacity(max_level + 1);
        for _ in 0..=max_level {
            layers.push(Vec::new());
        }

        Self {
            max_neighbors,
            max_level,
            current_highest_level: 0,
            entry_node_id: None,
            layers,
        }
    }

    pub fn insert_node_topology(&mut self, node_id: usize) -> usize {
        let assigned_level = self.generate_random_level();

        if self.entry_node_id.is_none() {
            self.entry_node_id = Some(node_id);
            self.current_highest_level = assigned_level;
        }

        for level in 0..=assigned_level {
            let layer_buffer = &mut self.layers[level];
            let target_tail_index = node_id * self.max_neighbors;

            // Absolute invariant guard: Ensure slot boundaries are physically initialized with MAX sentinels
            if layer_buffer.len() <= target_tail_index {
                layer_buffer.resize(target_tail_index + self.max_neighbors, usize::MAX);
            } else {
                // Memory block already expanded by other routines, overwrite local slots directly to prune garbage residue
                for offset in 0..self.max_neighbors {
                    layer_buffer[target_tail_index + offset] = usize::MAX;
                }
            }
        }

        if assigned_level > self.current_highest_level {
            self.current_highest_level = assigned_level;
            self.entry_node_id = Some(node_id);
        }

        assigned_level
    }

    pub fn add_directional_edge(&mut self, level: usize, source_id: usize, target_id: usize) {
        let layer_buffer = &mut self.layers[level];
        let base_offset = source_id * self.max_neighbors;

        for offset in 0..self.max_neighbors {
            let slot_idx = base_offset + offset;
            if layer_buffer[slot_idx] == target_id {
                return;
            }
            if layer_buffer[slot_idx] == usize::MAX {
                layer_buffer[slot_idx] = target_id;
                return;
            }
        }
    }

    #[inline(always)]
    pub fn get_neighbors(&self, level: usize, node_id: usize) -> &[usize] {
        let layer_buffer = &self.layers[level];
        let base_offset = node_id * self.max_neighbors;

        if base_offset >= layer_buffer.len() {
            return &[];
        }

        let full_slice = &layer_buffer[base_offset..base_offset + self.max_neighbors];

        if let Some(sentinel_pos) = full_slice.iter().position(|&id| id == usize::MAX) {
            &full_slice[..sentinel_pos]
        } else {
            full_slice
        }
    }

    /// Replaces a node's entire neighbour list at a level with `neighbors`, padding any unused
    /// slots with the `usize::MAX` sentinel so [`get_neighbors`] truncates correctly. Extra entries
    /// beyond `max_neighbors` are ignored.
    pub fn set_neighbors(&mut self, level: usize, node_id: usize, neighbors: &[usize]) {
        let layer_buffer = &mut self.layers[level];
        let base_offset = node_id * self.max_neighbors;
        for offset in 0..self.max_neighbors {
            layer_buffer[base_offset + offset] = neighbors.get(offset).copied().unwrap_or(usize::MAX);
        }
    }

    #[inline(always)]
    pub fn overwrite_edge_slot(
        &mut self,
        level: usize,
        node_id: usize,
        slot_idx: usize,
        target_id: usize,
    ) {
        let base_offset = node_id * self.max_neighbors;
        self.layers[level][base_offset + slot_idx] = target_id;
    }

    #[inline(always)]
    pub fn max_neighbors(&self) -> usize {
        self.max_neighbors
    }

    #[inline(always)]
    pub fn entry_node_id(&self) -> Option<usize> {
        self.entry_node_id
    }

    #[inline(always)]
    pub fn current_highest_level(&self) -> usize {
        self.current_highest_level
    }

    fn generate_random_level(&self) -> usize {
        // No hierarchy is possible with a single layer or a degenerate fan-out (ln(1) == 0 would
        // otherwise divide by zero and produce a non-finite level).
        if self.max_level == 0 || self.max_neighbors <= 1 {
            return 0;
        }
        let mut rng = rand::thread_rng();
        // Draw strictly inside (0, 1] so ln() never sees 0 and never yields a non-finite value.
        let factor: f64 = 1.0 - rng.gen::<f64>();
        // mL = 1 / ln(M); level = floor(-ln(u) * mL)  — the canonical HNSW level distribution.
        let m_l = 1.0 / (self.max_neighbors as f64).ln();
        let level = (-factor.ln() * m_l) as usize;
        std::cmp::min(level, self.max_level)
    }
}
