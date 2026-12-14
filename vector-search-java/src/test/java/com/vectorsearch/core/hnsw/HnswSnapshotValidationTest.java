package com.vectorsearch.core.hnsw;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 快照头部与写盘参数的防御性校验。
 *
 * <p>损坏的头部（dimension = -512、nodeCount = 21 亿）会让读取端
 * {@code new float[负数]} 抛 NegativeArraySizeException，看起来像代码 bug，
 * 实际是文件坏了。这里要求统一抛 IOException，并说清哪个字段非法。
 */
class HnswSnapshotValidationTest {

    private static final int DIM = 4;

    private static HnswIndex populated(int nodes) {
        HnswIndex index = new HnswIndex(DIM, HnswParams.of(4, 20), 1L);
        for (int id = 0; id < nodes; id++) {
            float[] vector = new float[DIM];
            vector[id % DIM] = 1f;
            index.add(id, vector);
        }
        return index;
    }

    private static void patchInt(Path file, int offset, int value) throws IOException {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.WRITE)) {
            ByteBuffer buffer = ByteBuffer.allocate(Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            buffer.putInt(value);
            buffer.flip();
            channel.write(buffer, offset);
        }
    }

    @Test
    @DisplayName("dimension 为负 -> IOException，而不是 NegativeArraySizeException")
    void negativeDimensionRejected(@TempDir Path dir) throws IOException {
        Path snapshot = dir.resolve("index.snapshot");
        populated(3).writeTo(snapshot);

        // 头部：魔数 8 字节 + 版本 4 字节，dimension 从偏移 12 开始
        patchInt(snapshot, 12, -512);

        IOException error = assertThrows(IOException.class, () -> HnswSnapshot.read(snapshot));
        assertTrue(error.getMessage().contains("dimension"), error.getMessage());
    }

    @Test
    @DisplayName("nodeCount 超出上界 -> IOException，且在分配数组之前拒绝")
    void hugeNodeCountRejected(@TempDir Path dir) throws IOException {
        Path snapshot = dir.resolve("index.snapshot");
        populated(3).writeTo(snapshot);

        // 偏移 32 = nodeCount
        patchInt(snapshot, 32, Integer.MAX_VALUE);

        IOException error = assertThrows(IOException.class, () -> HnswSnapshot.read(snapshot));
        assertTrue(error.getMessage().contains("nodeCount"), error.getMessage());
    }

    @Test
    @DisplayName("写盘时拒绝非有限/非正的 quantScale")
    void writeRejectsInvalidQuantScale(@TempDir Path dir) {
        HnswSnapshot.Data data = new HnswSnapshot.Data(
                4, 4, 10, 0.5,
                Float.NaN,
                0, -1, -1, 0,
                null,
                new byte[0],
                new int[0],
                new byte[0],
                new int[0],
                new short[0],
                new int[0],
                new int[0]);

        Path target = dir.resolve("bad.snapshot");
        IOException error = assertThrows(IOException.class,
                () -> HnswSnapshot.write(target, data));
        assertTrue(error.getMessage().contains("刻度"), error.getMessage());
    }

    @Test
    @DisplayName("快照往返后容量按 nodeCount 一次分配到位")
    void restoreAllocatesBasedOnNodeCount(@TempDir Path dir) throws IOException {
        Path snapshot = dir.resolve("index.snapshot");
        HnswIndex original = populated(10);
        original.writeTo(snapshot);

        HnswIndex restored = HnswIndex.readFrom(snapshot);

        assertEquals(10, restored.size());
        assertEquals(Math.max(10, 1024), restored.capacity());
    }
}
