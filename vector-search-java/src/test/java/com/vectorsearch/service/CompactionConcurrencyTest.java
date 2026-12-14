package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.config.VectorSearchProperties;
import com.vectorsearch.core.SearchResult;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 并发压实的回归测试：压实期间继续写入，一条都不能丢；查询不能中断。
 *
 * <p>旧的 {@code compact()} 用 {@code previous.forEach} 把活节点搬进新图，
 * 建图全程持读锁。结果是 10 万点压实要 113 秒，这 113 秒里所有写线程都被挡住；
 * 如果为了不挡写而放开锁，则「快照之后、换索引之前」的 add 会写进旧图，
 * 换引用后永久丢失。这里用「短暂拷贝 + delta 回放」同时解决两件事，
 * 测试要证明的正是：并发写入的每一条都还在。
 */
class CompactionConcurrencyTest {

    private static final int DIM = 16;

    private static VectorSearchProperties properties() {
        return new VectorSearchProperties(
                null,
                0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, "./target/test-compaction", 300, 50, "f32"),
                new VectorSearchProperties.Search("hybrid", 50, 60, false, 20, 1.0, 1.0),
                null,
                new VectorSearchProperties.Maintenance(false, 0.1));
    }

    private static float[] vector(int seed) {
        Random random = new Random(seed);
        float[] vector = new float[DIM];
        for (int i = 0; i < DIM; i++) {
            vector[i] = (float) random.nextGaussian();
        }
        return vector;
    }

    private static void await(Future<?> future) throws Exception {
        future.get(120, TimeUnit.SECONDS);
    }

    @Test
    @DisplayName("稠密索引并发压实：零丢失 + 查询连续可用")
    void denseCompactionLosesNoConcurrentAdds() throws Exception {
        VectorSearchProperties properties = properties();
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager manager = new VectorIndexManager(properties, store);

        int initial = 300;
        for (int id = 0; id < initial; id++) {
            store.put(id, "doc-" + id);
            manager.add(id, vector(id));
        }
        for (int id = 0; id < 80; id++) {
            store.remove(id);
        }

        int adders = 4;
        int perAdder = 50;
        Set<Integer> addedIds = ConcurrentHashMap.newKeySet();
        ExecutorService pool = Executors.newFixedThreadPool(adders + 2);
        CountDownLatch start = new CountDownLatch(1);
        AtomicBoolean stopSearching = new AtomicBoolean();
        AtomicInteger searches = new AtomicInteger();
        AtomicReference<Throwable> failure = new AtomicReference<>();

        List<Future<?>> futures = new ArrayList<>();
        try {
            futures.add(pool.submit(() -> {
                start.await();
                for (int round = 0; round < 4; round++) {
                    manager.compact();
                }
                return null;
            }));

            for (int t = 0; t < adders; t++) {
                final int offset = t * perAdder;
                futures.add(pool.submit(() -> {
                    start.await();
                    for (int i = 0; i < perAdder; i++) {
                        int id = 1000 + offset + i;
                        store.put(id, "doc-" + id);
                        manager.add(id, vector(id));
                        addedIds.add(id);
                    }
                    return null;
                }));
            }

            futures.add(pool.submit(() -> {
                start.await();
                // 至少搜一次，之后一直搜到压实与写入结束
                do {
                    List<SearchResult> hits = manager.search(vector(1), 5, 30);
                    if (hits == null) {
                        failure.compareAndSet(null, new AssertionError("search 返回 null"));
                    }
                    searches.incrementAndGet();
                } while (!stopSearching.get());
                return null;
            }));

            start.countDown();
            // 前 adders+1 个是压实与写入，最后一个是搜索线程
            for (int i = 0; i < adders + 1; i++) {
                await(futures.get(i));
            }
            stopSearching.set(true);
            await(futures.get(futures.size() - 1));
        } finally {
            stopSearching.set(true);
            pool.shutdownNow();
        }

        if (failure.get() != null) {
            throw new AssertionError("搜索线程失败", failure.get());
        }
        assertTrue(searches.get() > 0, "压实期间搜索必须能继续执行");

        int expected = (initial - 80) + adders * perAdder;
        assertEquals(expected, manager.size(),
                "压实期间写入的向量一条都不能丢");

        Set<Integer> indexed = ConcurrentHashMap.newKeySet();
        manager.index().forEach((id, v) -> indexed.add(id));
        for (int id = 80; id < initial; id++) {
            assertTrue(indexed.contains(id), "存活旧文档丢失: " + id);
        }
        for (int id : addedIds) {
            assertTrue(indexed.contains(id), "并发新增文档丢失: " + id);
        }
        for (int id = 0; id < 80; id++) {
            assertTrue(!indexed.contains(id), "墓碑文档不该留在新图里: " + id);
        }
    }

    @Test
    @DisplayName("BM25 原子重建：零丢失 + 重建期间查询不中断")
    void bm25RebuildLosesNoConcurrentAdds() throws Exception {
        DocumentStore store = new DocumentStore(new ObjectMapper());
        SparseIndexManager sparse = new SparseIndexManager(store);

        int initial = 150;
        for (int id = 0; id < initial; id++) {
            String text = "token" + id + " 正文";
            store.put(id, text);
            sparse.add(id, text);
        }

        int adders = 4;
        int perAdder = 40;
        ExecutorService pool = Executors.newFixedThreadPool(adders + 2);
        CountDownLatch start = new CountDownLatch(1);
        AtomicBoolean stopSearching = new AtomicBoolean();
        AtomicInteger searches = new AtomicInteger();
        AtomicReference<Throwable> failure = new AtomicReference<>();
        List<Future<?>> futures = new ArrayList<>();

        try {
            futures.add(pool.submit(() -> {
                start.await();
                for (int round = 0; round < 4; round++) {
                    sparse.rebuildFromDocuments();
                }
                return null;
            }));

            for (int t = 0; t < adders; t++) {
                final int offset = t * perAdder;
                futures.add(pool.submit(() -> {
                    start.await();
                    for (int i = 0; i < perAdder; i++) {
                        int id = 1000 + offset + i;
                        String text = "token" + id + " 新增正文";
                        store.put(id, text);
                        sparse.add(id, text);
                    }
                    return null;
                }));
            }

            futures.add(pool.submit(() -> {
                start.await();
                do {
                    List<SearchResult> hits = sparse.search("token1", 5);
                    if (hits == null) {
                        failure.compareAndSet(null, new AssertionError("search 返回 null"));
                    }
                    searches.incrementAndGet();
                } while (!stopSearching.get());
                return null;
            }));

            start.countDown();
            for (int i = 0; i < adders + 1; i++) {
                await(futures.get(i));
            }
            stopSearching.set(true);
            await(futures.get(futures.size() - 1));
        } finally {
            stopSearching.set(true);
            pool.shutdownNow();
        }

        if (failure.get() != null) {
            throw new AssertionError("搜索线程失败", failure.get());
        }
        assertTrue(searches.get() > 0, "重建期间 BM25 查询必须能继续执行");

        for (int id = 0; id < initial; id++) {
            assertTrue(contains(sparse.search("token" + id, 5), id),
                    "旧文档在重建后丢失: " + id);
        }
        for (int id = 1000; id < 1000 + adders * perAdder; id++) {
            assertTrue(contains(sparse.search("token" + id, 5), id),
                    "重建期间新增的文档丢失: " + id);
        }
    }

    private static boolean contains(List<SearchResult> hits, int id) {
        for (SearchResult hit : hits) {
            if (hit.id() == id) {
                return true;
            }
        }
        return false;
    }
}
