package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link DocumentStore} 的并发一致性测试。
 *
 * <p>六份状态（documents / metadata / deletedIds / sourceCounts / totalCharacters /
 * idSequence）必须一起变。以前每个容器单独线程安全，组合起来却会出现：
 * 重新插入已删除 id 时长度被扣两次、purgeDeleted 把刚 put 进来的活文档删掉、
 * count() 返回负数。
 */
class DocumentStoreConcurrencyTest {

    private static DocumentStore newStore() {
        return new DocumentStore(new ObjectMapper());
    }

    @Test
    @DisplayName("重新插入逻辑删除的 id 不会把 totalCharacters 扣成负数")
    void reinsertDeletedIdDoesNotDoubleSubtract() {
        DocumentStore store = newStore();
        store.put(1, "12345");
        store.remove(1);
        assertEquals(0, store.totalCharacters(), "删除时已经扣过一次");

        store.put(1, "abc");

        assertEquals(3, store.totalCharacters(), "只该加上新文本长度，不能再减旧长度");
        assertEquals(1, store.count());
        assertEquals(0, store.deletedCount());
        assertEquals("abc", store.get(1).orElseThrow());
    }

    @Test
    @DisplayName("purgeDeleted 不能删掉清理期间重新 put 进来的活文档")
    void purgeCannotDeleteReinsertedLiveDocument() {
        DocumentStore store = newStore();
        store.put(1, "旧内容");
        store.remove(1);

        // 压实方在重建开始前拍下墓碑快照
        Set<Integer> snapshot = store.deletedIdSnapshot();

        // 重建期间用户重新上传了同一个 id
        store.put(1, "新内容");

        int purged = store.purgeDeleted(snapshot);

        assertEquals(0, purged, "它已经活过来了，不能再按墓碑清掉");
        assertEquals("新内容", store.get(1).orElseThrow(), "刚写入的原文不能被误删");
        assertEquals(1, store.count());
        assertEquals(0, store.deletedCount());
    }

    @Test
    @DisplayName("idSequence 到 Integer.MAX_VALUE 时拒绝再自增，而不是回绕成负数")
    void idSequenceRejectsOverflow() {
        DocumentStore store = newStore();
        store.put(Integer.MAX_VALUE, "最大的 id");

        IllegalStateException error = assertThrows(IllegalStateException.class, store::nextId);
        assertTrue(error.getMessage().contains("id"));
    }

    @Test
    @DisplayName("并发 put/remove/purge 后：count 非负、计数与原文一致、list 不含 null")
    void concurrentMutationsKeepInvariants() throws Exception {
        DocumentStore store = newStore();
        int docs = 60;
        for (int id = 0; id < docs; id++) {
            store.put(id, "document-" + id);
        }

        int threads = 8;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        try {
            for (int t = 0; t < threads; t++) {
                final int seed = t;
                futures.add(pool.submit(() -> {
                    start.await();
                    java.util.Random random = new java.util.Random(seed);
                    for (int i = 0; i < 2_000; i++) {
                        int id = random.nextInt(docs);
                        if (random.nextBoolean()) {
                            store.remove(id);
                        } else {
                            store.put(id, "text-" + seed + "-" + i);
                        }
                        if (i % 50 == 0) {
                            store.purgeDeleted();
                        }
                    }
                    return null;
                }));
            }
            start.countDown();
            for (Future<?> future : futures) {
                future.get(60, TimeUnit.SECONDS);
            }
        } finally {
            pool.shutdownNow();
        }

        assertTrue(store.count() >= 0, "count 不能为负");
        assertTrue(store.totalCharacters() >= 0, "totalCharacters 不能为负");
        DocumentStore.Page page = store.list(0, 10_000, null);
        long characters = 0;
        for (DocumentStore.DocumentView view : page.items()) {
            assertNotNull(view.text(), "list() 不能返回 null 原文");
            assertFalse(store.isDeleted(view.id()), "list() 不能包含墓碑");
            characters += view.text().length();
        }
        assertEquals(characters, store.totalCharacters(),
                "totalCharacters 必须等于当前存活原文长度之和");
        assertEquals(page.items().size(), store.count());
    }

    @Test
    @DisplayName("并发 nextId 不重号")
    void concurrentNextIdIsUnique() throws Exception {
        DocumentStore store = newStore();
        int threads = 8;
        int perThread = 200;
        Set<Integer> ids = ConcurrentHashMap.newKeySet();
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        try {
            for (int t = 0; t < threads; t++) {
                futures.add(pool.submit(() -> {
                    start.await();
                    for (int i = 0; i < perThread; i++) {
                        int id = store.nextId();
                        assertTrue(ids.add(id), "nextId 重复: " + id);
                    }
                    return null;
                }));
            }
            start.countDown();
            for (Future<?> future : futures) {
                future.get(30, TimeUnit.SECONDS);
            }
        } finally {
            pool.shutdownNow();
        }

        assertEquals(threads * perThread, ids.size());
    }

    @Test
    @DisplayName("并发重插/删除同一批 id，totalCharacters 始终与存活原文一致")
    void concurrentReinsertKeepsCharacterCount() throws Exception {
        DocumentStore store = newStore();
        for (int id = 0; id < 20; id++) {
            store.put(id, "原文" + id);
        }

        ExecutorService pool = Executors.newFixedThreadPool(4);
        CountDownLatch start = new CountDownLatch(1);
        AtomicReference<Throwable> failure = new AtomicReference<>();
        List<Future<?>> futures = new ArrayList<>();
        try {
            for (int t = 0; t < 4; t++) {
                final int seed = t;
                futures.add(pool.submit(() -> {
                    try {
                        start.await();
                        for (int i = 0; i < 1_000; i++) {
                            int id = (seed + i) % 20;
                            store.remove(id);
                            store.put(id, "新原文-" + seed + "-" + i);
                        }
                    } catch (Throwable e) {
                        failure.set(e);
                    }
                    return null;
                }));
            }
            start.countDown();
            for (Future<?> future : futures) {
                future.get(60, TimeUnit.SECONDS);
            }
        } finally {
            pool.shutdownNow();
        }

        assertNullFailure(failure.get());
        long characters = 0;
        for (DocumentStore.DocumentView view : store.list(0, 1_000, null).items()) {
            characters += view.text().length();
        }
        assertEquals(characters, store.totalCharacters());
    }

    private static void assertNullFailure(Throwable failure) {
        if (failure != null) {
            throw new AssertionError("并发线程抛异常", failure);
        }
    }
}
