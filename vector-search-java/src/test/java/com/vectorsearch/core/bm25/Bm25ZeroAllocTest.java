package com.vectorsearch.core.bm25;

import com.vectorsearch.core.SearchResult;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * BM25 去掉 {@code HashMap<Integer, Double>} 之后的排序正确性。
 *
 * <p>stamp 数组 + ThreadLocal scratch 是「按内部 doc 号索引」的，最容易出的错是：
 * <ul>
 *   <li>stamp 没清干净，上一轮的分数漏进本轮；</li>
 *   <li>top-k 小顶堆的 tie-break 写反，同分时 id 顺序与 {@link SearchResult} 不一致；</li>
 *   <li>并发线程共用了同一份 scratch。</li>
 * </ul>
 * 这个测试用重复查询、并发查询和「查询中途扩容 doc 数组」三种方式把它们钉住。
 */
class Bm25ZeroAllocTest {

    private static final int DOCS = 300;

    private static Bm25Index build(int count) {
        Bm25Index index = new Bm25Index();
        for (int id = 0; id < count; id++) {
            // 每篇都有唯一 token，同时混入公共 token，制造同分/近分候选
            index.add(id, "token" + id + " common shared 向量检索");
        }
        return index;
    }

    private static final String[] QUERIES = {
            "token5",
            "common",
            "shared 向量",
            "token12 token13",
            "token299 common"
    };

    private static String signature(List<SearchResult> results) {
        StringBuilder builder = new StringBuilder();
        for (SearchResult result : results) {
            builder.append(result.id()).append(':')
                    .append(Float.floatToIntBits(result.score())).append(',');
        }
        return builder.toString();
    }

    private static String runAll(Bm25Index index, String[] queries, int k) {
        StringBuilder builder = new StringBuilder();
        for (String query : queries) {
            builder.append(signature(index.search(query, k))).append('|');
        }
        return builder.toString();
    }

    @Test
    @DisplayName("重复查询的 top-k 分数与顺序逐位稳定")
    void repeatedQueriesAreStable() {
        Bm25Index index = build(DOCS);
        String expected = runAll(index, QUERIES, 10);

        for (int round = 0; round < 20; round++) {
            assertEquals(expected, runAll(index, QUERIES, 10),
                    "第 " + round + " 轮结果漂移：stamp 或 top-k 堆可能没清干净");
        }
    }

    @Test
    @DisplayName("多线程并发查询各自复用 scratch，结果与串行一致")
    void concurrentQueriesMatchSerial() throws Exception {
        Bm25Index index = build(DOCS);
        String serial = runAll(index, QUERIES, 10);

        int threads = 8;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<String>> futures = new ArrayList<>();
        try {
            for (int t = 0; t < threads; t++) {
                futures.add(pool.submit(() -> {
                    start.await();
                    StringBuilder builder = new StringBuilder();
                    for (int round = 0; round < 20; round++) {
                        builder.append(runAll(index, QUERIES, 10));
                    }
                    return builder.toString();
                }));
            }
            start.countDown();
            for (Future<String> future : futures) {
                assertEquals(serial.repeat(20), future.get(60, TimeUnit.SECONDS));
            }
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    @DisplayName("doc 数组扩容后查询仍与一次性建好的索引一致")
    void scratchesGrowWithDocumentCount() {
        Bm25Index growing = build(50);
        growing.search("token5", 10); // 先让 scratch 按 50 篇分配

        for (int id = 50; id < DOCS; id++) {
            growing.add(id, "token" + id + " common shared 向量检索");
        }

        Bm25Index allAtOnce = build(DOCS);
        assertEquals(runAll(allAtOnce, QUERIES, 10), runAll(growing, QUERIES, 10),
                "扩容后的 scratch 不能残留旧长度/旧 stamp");
    }

    @Test
    @DisplayName("原生过滤下推：打分阶段就跳过不合格 id")
    void nativeFilterPushdown() {
        Bm25Index index = build(DOCS);
        java.util.function.IntPredicate filter = id -> id % 10 == 0;

        List<SearchResult> results = index.search("common", 15, filter);

        assertEquals(15, results.size(), "合格文档远多于 topK，应该拿满");
        for (SearchResult result : results) {
            assertTrue(filter.test(result.id()), "过滤结果里出现了不合格 id: " + result.id());
        }

        // 过滤条件筛掉全部时返回空，而不是退回未过滤结果
        assertTrue(index.search("common", 10, id -> false).isEmpty());
    }

    @Test
    @DisplayName("同分候选按业务 id 升序，且不返回重复 id")
    void tiesAreBrokenByAscendingId() {
        Bm25Index index = new Bm25Index();
        // 三篇内容完全相同的文档：BM25 分数会精确相等
        for (int id : new int[]{9, 3, 7}) {
            index.add(id, "identical text token");
        }

        List<SearchResult> results = index.search("identical", 3);

        assertEquals(3, results.size());
        assertEquals(List.of(3, 7, 9), results.stream().map(SearchResult::id).toList());
        assertFalse(results.get(0).score() != results.get(1).score(),
                "前提：三篇同文文档的分数应该相等");
    }
}
