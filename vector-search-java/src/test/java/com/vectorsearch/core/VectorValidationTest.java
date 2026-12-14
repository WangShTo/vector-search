package com.vectorsearch.core;

import com.vectorsearch.core.bruteforce.BruteForceIndex;
import com.vectorsearch.core.hnsw.HnswIndex;
import com.vectorsearch.core.hnsw.HnswParams;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 向量校验与极端值归一化的回归测试。
 *
 * <p>NaN/Infinity 不会让距离计算抛异常，只会让比较静默失效
 *（NaN 与任何数比较都是 false），必须入口拒绝。
 *
 * <p>另一个更隐蔽：{@code x*x} 在 {@code |x| > ~1.8e19} 时溢出成 Infinity，
 * 归一化得到 {@code 1/Infinity = 0}，整条向量被清零，而且不报任何错。
 */
class VectorValidationTest {

    private static final int DIM = 4;

    private static HnswIndex hnsw() {
        return new HnswIndex(DIM, HnswParams.of(4, 20), 1L);
    }

    @Test
    @DisplayName("HNSW 拒绝 NaN 向量")
    void hnswRejectsNaN() {
        float[] vector = {1f, Float.NaN, 0f, 0f};
        assertThrows(IllegalArgumentException.class, () -> hnsw().add(1, vector));
    }

    @Test
    @DisplayName("HNSW 拒绝 Infinity 向量")
    void hnswRejectsInfinity() {
        float[] vector = {1f, Float.POSITIVE_INFINITY, 0f, 0f};
        assertThrows(IllegalArgumentException.class, () -> hnsw().add(1, vector));
    }

    @Test
    @DisplayName("暴力检索同样拒绝 NaN/Infinity")
    void bruteForceRejectsNonFinite() {
        BruteForceIndex index = new BruteForceIndex(DIM);
        assertThrows(IllegalArgumentException.class,
                () -> index.add(1, new float[]{Float.NaN, 0f, 0f, 0f}));
        assertThrows(IllegalArgumentException.class,
                () -> index.add(1, new float[]{Float.NEGATIVE_INFINITY, 0f, 0f, 0f}));
    }

    @Test
    @DisplayName("NaN 查询在检索入口被拒绝")
    void searchRejectsNaNAndWrongDimension() {
        HnswIndex index = hnsw();
        index.add(1, new float[]{1f, 0f, 0f, 0f});

        assertThrows(IllegalArgumentException.class,
                () -> index.search(new float[]{Float.NaN, 0f, 0f, 0f}, 5, 20));
        assertThrows(IllegalArgumentException.class,
                () -> index.search(new float[]{1f, 0f}, 5, 20));
    }

    @Test
    @DisplayName("极端有限 float 归一化后仍是单位向量，不产生 NaN/Infinity")
    void normalizationSurvivesFloatSquareOverflow() {
        float[] extreme = {
                Float.MAX_VALUE,
                -Float.MAX_VALUE,
                Float.MAX_VALUE / 2,
                -Float.MAX_VALUE / 3
        };

        DistanceMetrics.normalizeInPlace(extreme);

        double sumOfSquares = 0;
        for (float value : extreme) {
            assertTrue(Float.isFinite(value), "归一化后出现非有限值");
            sumOfSquares += (double) value * value;
        }
        assertEquals(1.0, sumOfSquares, 1e-4, "归一化后 L2 范数应为 1");
    }

    @Test
    @DisplayName("极端向量可以入 HNSW 并正常检索（分数有限且接近 1）")
    void extremeVectorRemainsSearchable() {
        HnswIndex index = hnsw();
        float[] extreme = {3.0e38f, -2.0e38f, 1.0e38f, -1.0e38f};
        index.add(7, extreme);

        var hits = index.search(extreme, 1, 10);

        assertEquals(1, hits.size());
        assertEquals(7, hits.get(0).id());
        assertTrue(Float.isFinite(hits.get(0).score()));
        assertTrue(hits.get(0).score() > 0.99f, "同一条向量与自己的余弦应接近 1");
    }

    @Test
    @DisplayName("normalizedCopy 不改入参，且结果有限")
    void normalizedCopyDoesNotMutateInput() {
        float[] original = {Float.MAX_VALUE, 0f, 0f, 0f};
        float[] copy = DistanceMetrics.normalizedCopy(original);

        assertEquals(Float.MAX_VALUE, original[0]);
        for (float value : copy) {
            assertTrue(Float.isFinite(value));
        }
        assertEquals(1.0f, copy[0], 1e-6);
    }
}
