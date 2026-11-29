#[derive(Clone, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    buffer: u64,
    buffered: u32,
}

impl BitWriter {
    #[inline]
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            buffer: 0,
            buffered: 0,
        }
    }

    /// Writes the low `count` bits, least-significant bit first.
    #[inline]
    pub(crate) fn write(&mut self, count: u32, bits: u64) {
        debug_assert!(count <= 56);
        // Some JPEG XL varint fields deliberately pass the top carry bit in
        // `bits` (notably 512 encoded as an 8-bit payload plus an implicit
        // high bit). Keep that carry in the buffer, matching the normative
        // LSB-first writer used by the reference bitstream.
        self.buffer |= bits << self.buffered;
        self.buffered += count;
        while self.buffered >= 8 {
            self.bytes.push(self.buffer as u8);
            self.buffer >>= 8;
            self.buffered -= 8;
        }
    }

    /// Looks up and packs up to eight tokenized values without materializing
    /// intermediate count and bit arrays.
    #[inline]
    pub(crate) fn write_lookup_batch(
        &mut self,
        values: &[u32],
        counts: &[u8],
        bits: &[u32],
        start: usize,
        end: usize,
    ) {
        debug_assert!(start <= end && end <= values.len() && end - start <= 8);
        let mut accumulator = self.buffer;
        let mut buffered = self.buffered;
        for &value in &values[start..end] {
            let index = value as usize;
            debug_assert!(index < counts.len() && index < bits.len());
            let count = u32::from(counts[index]);
            let value = u64::from(bits[index]);
            let previous = buffered;
            accumulator |= value << previous;
            buffered += count;
            if buffered >= 64 {
                self.bytes.extend_from_slice(&accumulator.to_le_bytes());
                let shift = 64 - previous;
                accumulator = if shift == 64 { 0 } else { value >> shift };
                buffered -= 64;
            }
        }
        let full_bytes = buffered / 8;
        if full_bytes != 0 {
            let encoded = accumulator.to_le_bytes();
            self.bytes
                .extend_from_slice(&encoded[..full_bytes as usize]);
            accumulator >>= full_bytes * 8;
            buffered -= full_bytes * 8;
        }
        self.buffer = accumulator;
        self.buffered = buffered;
    }

    #[inline]
    pub(crate) fn pad_to_byte(&mut self) {
        if self.buffered != 0 {
            self.write(8 - self.buffered, 0);
        }
    }

    #[inline]
    pub(crate) fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.buffered as usize
    }

    pub(crate) fn append(&mut self, other: &Self) {
        if self.buffered == 0 {
            self.bytes.extend_from_slice(&other.bytes);
            self.buffer = other.buffer;
            self.buffered = other.buffered;
            return;
        }
        for &byte in &other.bytes {
            self.write(8, u64::from(byte));
        }
        if other.buffered != 0 {
            self.write(other.buffered, other.buffer);
        }
    }

    pub(crate) fn into_padded_bytes(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::BitWriter;

    #[test]
    fn writes_lsb_first_across_boundaries() {
        let mut writer = BitWriter::default();
        writer.write(4, 0b1010);
        writer.write(6, 0b11_1100);
        assert_eq!(writer.into_padded_bytes(), [0xca, 0x03]);
    }

    #[test]
    fn append_preserves_partial_bits() {
        let mut a = BitWriter::default();
        a.write(3, 0b101);
        let mut b = BitWriter::default();
        b.write(7, 0b110_0110);
        a.append(&b);
        assert_eq!(a.into_padded_bytes(), [0x35, 0x03]);
    }

    #[test]
    fn batch_matches_scalar_writes() {
        let values = [3_u32, 7, 2, 8, 4, 6, 1, 5];
        let counts = [0_u8, 5, 1, 3, 7, 13, 9, 11, 16];
        let bits = [0_u32, 0x12, 1, 5, 0x45, 0x1234, 0x155, 0x5a3, 0xbeef];
        let mut scalar = BitWriter::default();
        let mut batch = BitWriter::default();
        scalar.write(5, 0x13);
        batch.write(5, 0x13);
        for &value in &values[1..7] {
            let value = value as usize;
            scalar.write(u32::from(counts[value]), u64::from(bits[value]));
        }
        batch.write_lookup_batch(&values, &counts, &bits, 1, 7);
        assert_eq!(batch.into_padded_bytes(), scalar.into_padded_bytes());
    }
}
