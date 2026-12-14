package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 启动恢复的原子性。
 *
 * <p>旧实现先把 {@code this.index = restored} 换上去，再读 documents.jsonl。
 * 如果原文文件缺失或读失败，服务会处在一个「有向量、没原文」的半恢复状态：
 * 检索能命中 id，点开却是空白。现在要求原文先加载成功，再提交索引引用；
 * 任何一步失败都回滚成干净的空索引。
 */
class VectorIndexManagerRestoreTest {

    private static final int DIM = 8;

    private static VectorSearchProperties properties(Path dataDir) {
        return new VectorSearchProperties(
                null,
                0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, dataDir.toString(), 300, 50, "f32"),
                null,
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

    private static VectorIndexManager seededManager(VectorSearchProperties properties,
                                                    DocumentStore store) {
        VectorIndexManager manager = new VectorIndexManager(properties, store);
        for (int id = 1; id <= 3; id++) {
            store.put(id, "doc-" + id, DocumentStore.DocMeta.of("a.md", id));
            manager.add(id, vector(id));
        }
        manager.snapshot();
        return manager;
    }

    @Test
    @DisplayName("快照与原文都在时，完整恢复")
    void restoresBothIndexAndDocuments(@TempDir Path dir) {
        VectorSearchProperties properties = properties(dir);
        VectorIndexManager source = seededManager(properties, new DocumentStore(new ObjectMapper()));
        assertTrue(Files.exists(source.snapshotPath()));
        assertTrue(Files.exists(source.documentsPath()));

        DocumentStore restoredStore = new DocumentStore(new ObjectMapper());
        VectorIndexManager restored = new VectorIndexManager(properties, restoredStore);
        restored.restoreIfPresent();

        assertEquals(3, restored.size());
        assertEquals(VectorIndexManager.TYPE_HNSW, restored.indexType());
        assertEquals(3, restoredStore.count());
        assertEquals("doc-2", restoredStore.get(2).orElseThrow());
        assertEquals("a.md", restoredStore.sourceOf(2));
        assertNotNull(restored.restoredInMillis());
    }

    @Test
    @DisplayName("快照有节点但 documents.jsonl 缺失 -> 回滚成空索引")
    void missingDocumentsRollsBackToEmpty(@TempDir Path dir) throws Exception {
        VectorSearchProperties properties = properties(dir);
        VectorIndexManager source = seededManager(properties, new DocumentStore(new ObjectMapper()));
        Files.delete(source.documentsPath());

        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager manager = new VectorIndexManager(properties, store);
        manager.restoreIfPresent();

        assertEquals(0, manager.size(), "不能留下有向量没原文的半恢复状态");
        assertEquals(0, store.count());
        assertEquals(VectorIndexManager.TYPE_HNSW, manager.indexType(),
                "回滚后是配置决定的空索引");
    }

    @Test
    @DisplayName("快照文件损坏 -> 回滚成空索引，服务仍能启动")
    void corruptSnapshotRollsBackToEmpty(@TempDir Path dir) throws Exception {
        VectorSearchProperties properties = properties(dir);
        VectorIndexManager source = seededManager(properties, new DocumentStore(new ObjectMapper()));
        Files.writeString(source.snapshotPath(), "这不是一个有效的快照文件");

        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager manager = new VectorIndexManager(properties, store);
        manager.restoreIfPresent();

        assertEquals(0, manager.size());
        assertEquals(0, store.count());
        assertEquals(VectorIndexManager.TYPE_HNSW, manager.indexType());
    }
}
