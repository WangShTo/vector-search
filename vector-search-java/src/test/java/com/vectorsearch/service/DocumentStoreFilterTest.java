package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 多字段 metadata：持久化兼容、组合过滤、统计。
 *
 * <p>老 documents.jsonl 行没有 {@code metadata} 字段，必须还能读；
 * 新行要能原样往返。过滤规则是 AND across keys、OR across values。
 */
class DocumentStoreFilterTest {

    private static DocumentStore store() {
        return new DocumentStore(new ObjectMapper());
    }

    private static void seed(DocumentStore store) {
        store.put(1, "javadoc", DocumentStore.DocMeta.of("a.md", 1L),
                Map.of("lang", "java", "tier", "core"));
        store.put(2, "kotlin", DocumentStore.DocMeta.of("a.md", 1L),
                Map.of("lang", "kotlin", "tier", "core"));
        store.put(3, "python", DocumentStore.DocMeta.of("b.md", 1L),
                Map.of("lang", "python", "tier", "extra"));
        store.put(4, "deleted java", DocumentStore.DocMeta.of("a.md", 1L),
                Map.of("lang", "java", "tier", "core"));
        store.remove(4);
    }

    @Test
    @DisplayName("多字段过滤：AND across keys，OR across values，source 可合并")
    void matchesFilters() {
        DocumentStore store = store();
        seed(store);

        assertTrue(store.matchesFilters(1, null, Map.of(
                "lang", List.of("java", "rust"),
                "tier", List.of("core"))));
        assertFalse(store.matchesFilters(3, null, Map.of(
                "lang", List.of("java"),
                "tier", List.of("core"))), "tier 不匹配必须整体失败");
        assertFalse(store.matchesFilters(2, null, Map.of("lang", List.of("java"))));
        assertFalse(store.matchesFilters(4, null, Map.of()), "墓碑永远不匹配");

        // sources 与 filters.source 取并集
        assertTrue(store.matchesFilters(1, List.of("b.md"), Map.of("source", List.of("a.md"))));
        assertFalse(store.matchesFilters(2, List.of("b.md"), Map.of("source", List.of("zzz.md"))));
    }

    @Test
    @DisplayName("countMatchingLive / metadataKeys 反映组合条件")
    void countsAndMetadataKeys() {
        DocumentStore store = store();
        seed(store);

        assertEquals(1, store.countMatchingLive(null,
                Map.of("lang", List.of("java"), "tier", List.of("core"))));
        assertEquals(2, store.countMatchingLive(List.of("a.md"), Map.of()));
        assertEquals(3, store.countMatchingLive(null, Map.of()));

        Map<String, Integer> keys = store.metadataKeys();
        assertEquals(3, keys.get("source"));
        assertEquals(3, keys.get("lang"));
        assertEquals(3, keys.get("tier"));
    }

    @Test
    @DisplayName("metadata 写入 JSONL 并能原样读回")
    void metadataRoundTrips(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("documents.jsonl");
        DocumentStore store = store();
        seed(store);
        store.save(file);

        DocumentStore reloaded = store();
        assertEquals(4, reloaded.load(file));
        assertEquals(Map.of("lang", "java", "tier", "core"), reloaded.customMetadataOf(1));
        assertEquals(Map.of("lang", "python", "tier", "extra"), reloaded.customMetadataOf(3));
        assertTrue(reloaded.matchesFilters(1, null, Map.of("tier", List.of("core"))));
        assertEquals(1, reloaded.deletedCount());
    }

    @Test
    @DisplayName("老 JSONL（没有 metadata 字段）读成空 Map，不报错")
    void legacyLineWithoutMetadataLoads(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("legacy.jsonl");
        Files.writeString(file, """
                {"id":5,"text":"老文件的一行","deleted":false}
                {"id":6,"text":"老文件里带 source","deleted":false,"source":"old.md"}
                """);

        DocumentStore store = store();
        assertEquals(2, store.load(file));
        assertEquals(Map.of(), store.customMetadataOf(5));
        assertEquals(Map.of(), store.customMetadataOf(6));
        assertEquals("old.md", store.sourceOf(6));
        assertTrue(store.matchesFilters(5, null, Map.of()));
    }

    @Test
    @DisplayName("重新写入同一个 id 会替换 metadata，不残留旧 key")
    void reindexReplacesMetadata() {
        DocumentStore store = store();
        store.put(1, "old", DocumentStore.DocMeta.of("a.md", 1L), Map.of("lang", "java"));
        store.put(1, "new", DocumentStore.DocMeta.of("a.md", 2L), Map.of("tier", "core"));

        assertEquals(Map.of("tier", "core"), store.customMetadataOf(1));
        assertFalse(store.matchesFilters(1, null, Map.of("lang", List.of("java"))));
        assertTrue(store.matchesFilters(1, null, Map.of("tier", List.of("core"))));
    }
}
