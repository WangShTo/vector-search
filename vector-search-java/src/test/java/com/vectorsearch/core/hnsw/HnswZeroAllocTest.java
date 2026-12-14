package com.vectorsearch.core.hnsw;

import com.vectorsearch.core.SearchResult;
import com.vectorsearch.core.bruteforce.BruteForceIndex;
import com.vectorsearch.core.quant.Quantization;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.function.IntPredicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 原始类型堆重构后的正确性回归：
 * <ul>
 *   <li>f32 与 SQ8 的 top-k 在重复查询下逐位一致；</li>
 *   <li>过滤与不过滤两种路径都一致；</li>
 *   <li>多线程并发查询（各自复用 ThreadLocal scratch）结果与串行完全一致。</li>
 * </ul>
 *
 * <p>这里不测「有没有分配」——那是 JMH/分配 profiler 的事。这里守的是：
 * 复用堆和原始数组不能改变排序语义。<b>分数相同按 id 升序</b>这条尤其容易
 * 在堆实现里写反，写反后图构建和 top-k 都会漂移。
 */
class HnswZeroAllocTest {

    private static final int DIM = 32;
    private static final int NODES = 240;
    private static final int K = 10;
    private static final int EF = 60;

    private static float[] randomVector(int seed) {
        Random random = new Random(seed);
        float[] vector = new float[DIM];
        for (int i = 0; i < DIM; i++) {
            vector[i] = (float) random.nextGaussian();
        }
        return vector;
    }

    private static HnswIndex build(Quantization quantization) {
        HnswIndex index = new HnswIndex(DIM, HnswParams.of(8, 100), 7L, quantization);
        for (int id = 0; id < NODES; id++) {
            index.add(id, randomVector(id));
        }
        return index;
    }

    private static float[][] queries() {
        float[][] queries = new float[5][];
        for (int i = 0; i < queries.length; i++) {
            queries[i] = randomVector(10_000 + i);
        }
        return queries;
    }

    private static String signature(List<SearchResult> results) {
        StringBuilder builder = new StringBuilder();
        for (SearchResult result : results) {
            builder.append(result.id()).append(':')
                    .append(Float.floatToIntBits(result.score())).append(',');
        }
        return builder.toString();
    }

    private static String runAll(HnswIndex index, float[][] queries, IntPredicate filter) {
        StringBuilder builder = new StringBuilder();
        for (float[] query : queries) {
            builder.append(signature(index.search(query, K, EF, filter))).append('|');
        }
        return builder.toString();
    }

    @Test
    @DisplayName("f32：重复查询与过滤查询的 top-k 逐位稳定")
    void f32RepeatedAndFilteredResultsAreStable() {
        HnswIndex index = build(Quantization.NONE);
        float[][] queries = queries();
        IntPredicate filter = id -> id % 3 == 0;

        String unfiltered = runAll(index, queries, null);
        String filtered = runAll(index, queries, filter);

        for (int round = 0; round < 10; round++) {
            assertEquals(unfiltered, runAll(index, queries, null),
                    "第 " + round + " 轮未过滤结果漂移（堆的 tie-break 可能不一致）");
            assertEquals(filtered, runAll(index, queries, filter),
                    "第 " + round + " 轮过滤结果漂移");
        }

        for (float[] query : queries) {
            for (SearchResult hit : index.search(query, K, EF, filter)) {
                assertTrue(filter.test(hit.id()), "过滤结果里出现了不合格 id: " + hit.id());
            }
        }
    }

    @Test
    @DisplayName("sq8：重复查询与过滤查询的 top-k 逐位稳定")
    void sq8RepeatedAndFilteredResultsAreStable() {
        HnswIndex index = build(Quantization.SQ8);
        float[][] queries = queries();
        IntPredicate filter = id -> id % 4 == 0;

        String unfiltered = runAll(index, queries, null);
        String filtered = runAll(index, queries, filter);

        for (int round = 0; round < 10; round++) {
            assertEquals(unfiltered, runAll(index, queries, null),
                    "第 " + round + " 轮 SQ8 未过滤结果漂移");
            assertEquals(filtered, runAll(index, queries, filter),
                    "第 " + round + " 轮 SQ8 过滤结果漂移");
        }
    }

    @Test
    @DisplayName("exactFilteredSearch：f32 与暴力检索一致，sq8 与全量精确排序一致")
    void exactFilteredSearchIsExact() {
        float[][] queries = queries();
        IntPredicate filter = id -> id % 5 == 0;

        HnswIndex f32 = build(Quantization.NONE);
        BruteForceIndex brute = new BruteForceIndex(DIM);
        for (int id = 0; id < NODES; id++) {
            brute.add(id, randomVector(id));
        }
        for (float[] query : queries) {
            List<SearchResult> expected = brute.search(query, K, K, filter);
            List<SearchResult> actual = f32.exactFilteredSearch(query, K, filter);
            assertEquals(expected.size(), actual.size());
            for (int i = 0; i < expected.size(); i++) {
                assertEquals(expected.get(i).id(), actual.get(i).id(),
                        "f32 线性扫描的排序必须与暴力检索一致");
                assertEquals(expected.get(i).score(), actual.get(i).score(), 1e-5f);
            }
        }

        HnswIndex sq8 = build(Quantization.SQ8);
        for (float[] query : queries) {
            List<SearchResult> all = sq8.exactFilteredSearch(query, NODES, null);
            List<SearchResult> expected = all.stream()
                    .filter(hit -> filter.test(hit.id()))
                    .limit(K)
                    .toList();
            assertEquals(expected, sq8.exactFilteredSearch(query, K, filter),
                    "sq8 过滤精确扫描应是全量精确排序的子序列");
        }
    }

    @Test
    @DisplayName("多线程并发查询复用各自 scratch，结果与串行完全一致")
    void concurrentQueriesMatchSerialResults() throws Exception {
        for (Quantization quantization : new Quantization[]{Quantization.NONE, Quantization.SQ8}) {
            HnswIndex index = build(quantization);
            float[][] queries = queries();
            IntPredicate filter = id -> id % 3 == 0;

            String serialUnfiltered = runAll(index, queries, null);
            String serialFiltered = runAll(index, queries, filter);

            int threads = 8;
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            CountDownLatch start = new CountDownLatch(1);
            List<Future<String>> futures = new ArrayList<>();
            try {
                for (int t = 0; t < threads; t++) {
                    final boolean useFilter = t % 2 == 0;
                    futures.add(pool.submit(() -> {
                        start.await();
                        StringBuilder builder = new StringBuilder();
                        for (int round = 0; round < 20; round++) {
                            builder.append(runAll(index, queries, useFilter ? filter : null));
                        }
                        return builder.toString();
                    }));
                }
                start.countDown();
                for (int t = 0; t < threads; t++) {
                    String expected = t % 2 == 0 ? serialFiltered : serialUnfiltered;
                    String actual = futures.get(t).get(60, TimeUnit.SECONDS);
                    // 每次任务重复 20 轮，结果应是单轮结果的 20 次拼接
                    assertEquals(expected.repeat(20), actual,
                            "并发结果与串行不一致（mode=" + quantization.code()
                                    + ", filter=" + (t % 2 == 0) + "）");
                }
            } finally {
                pool.shutdownNow();
            }
        }
    }
}
