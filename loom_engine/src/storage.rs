/// Thread-safe, continuous memory storage unit tailored for vector embeddings.
/// This structural layout enforces absolute data locality by flattening all vectors
/// into a single contiguous block, avoiding memory fragmentation or pointer chasing.
pub struct VectorStorage {
    /// The monolithic contiguous backing slice hosting all coordinate raw values.
    buffer: Vec<f32>,
    /// Fixed structural dimension parameter defining logical bounds of individual vectors.
    dimension: usize,
    /// Total quantity of validated vector entities successfully preserved.
    count: usize,
}

impl VectorStorage {
    /// Constructs a fresh initialized instance allocation optimized for high-density vectors.
    ///
    /// # Arguments
    /// * `dimension` - The logical length constraint tracking incoming embedding arrays.
    pub fn new(dimension: usize) -> Self {
        Self {
            buffer: Vec::new(),
            dimension,
            count: 0,
        }
    }

    /// Appends a new coordinate payload array directly into the tail of the backing buffer.
    ///
    /// # Arguments
    /// * `vector` - The coordinate slice to ingest, size must strictly match structural dimension constraints.
    pub fn append(&mut self, vector: &[f32]) -> usize {
        // This MUST be a hard runtime check (not debug_assert): a wrong-length push would silently
        // misalign every subsequent `get` offset and corrupt the entire flattened buffer in release.
        assert_eq!(
            vector.len(),
            self.dimension,
            "Incompatible invariant: Vector dimension does not align with stored constraints."
        );

        let targeted_id = self.count;
        self.buffer.extend_from_slice(vector);
        self.count += 1;

        targeted_id
    }

    /// Exposes a reference window targeting a specific isolated vector bounds slice via index mapping.
    ///
    /// # Arguments
    /// * `id` - The numeric unique tracking identifier of the requested entry.
    #[inline(always)]
    pub fn get(&self, id: usize) -> &[f32] {
        let start_offset = id * self.dimension;
        &self.buffer[start_offset..start_offset + self.dimension]
    }

    /// Exposes the absolute internal continuous heap address boundary slice representing the full database.
    /// Crucial for feeding the 1-to-Many SIMD matrix engine with a singular zero-copy chunk.
    #[inline(always)]
    pub fn as_flattened_buffer(&self) -> &[f32] {
        &self.buffer
    }

    /// Utility accessor conveying the total record capacity metrics observed.
    #[inline(always)]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Utility accessor conveying the logical width dimensions bound to this storage stack.
    #[inline(always)]
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

#[cfg(test)]
mod tests {
    use super::VectorStorage;

    #[test]
    fn test_vector_storage_flattened_allocation() {
        let dim = 4;
        let mut storage = VectorStorage::new(dim);

        let vec_0 = vec![1.0, 2.0, 3.0, 4.0];
        let vec_1 = vec![5.0, 6.0, 7.0, 8.0];

        let id_0 = storage.append(&vec_0);
        let id_1 = storage.append(&vec_1);

        assert_eq!(id_0, 0);
        assert_eq!(id_1, 1);
        assert_eq!(storage.count(), 2);
        assert_eq!(storage.dimension(), dim);

        // Verify window slicing via index mapping
        assert_eq!(storage.get(0), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(storage.get(1), &[5.0, 6.0, 7.0, 8.0]);

        // Verify physical contiguous heap alignment
        let expected_buffer = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(storage.as_flattened_buffer(), expected_buffer.as_slice());
    }
}
