package com.vectorsearch.api;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.config.VectorSearchProperties;
import com.vectorsearch.service.DocumentStore;
import com.vectorsearch.service.SearchService;
import com.vectorsearch.service.SparseIndexManager;
import com.vectorsearch.service.VectorIndexManager;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;

/**
 * {@code DELETE /api/documents} 的清空语义。
 *
 * <p>以前清空只 reset 了稠密索引、清了 DocumentStore，<b>BM25 原封不动</b>：
 * 清空之后 {@code mode=bm25} 仍能搜到旧文档，但点开原文是空 ——
 * 三份状态互相矛盾。另一个问题是索引类型被硬编码成 hnsw，
 * 用着 hnsw-sq8 的用户清一次库就悄悄变成 f32，内存直接翻四倍。
 */
class DocumentControllerClearTest {

    private static final int DIM = 8;

    private static VectorSearchProperties properties(Path dataDir) {
        return new VectorSearchProperties(
                null,
                0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, dataDir.toString(), 300, 50, "f32"),
                new VectorSearchProperties.Search("vector", 50, 60, false, 20, 1.0, 1.0),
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

    @Test
    @DisplayName("清空会同时清掉 BM25，并保留原索引类型 hnsw-sq8")
    void clearWipesBm25AndKeepsSq8(@TempDir Path dir) {
        VectorSearchProperties properties = properties(dir);
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager dense = new VectorIndexManager(properties, store);
        SparseIndexManager sparse = new SparseIndexManager(store);
        // clear() 不碰 maintenance，直接传 null 省掉一个线程池
        DocumentController controller = new DocumentController(
                store, mock(SearchService.class), dense, sparse, properties, null);

        dense.reset(VectorIndexManager.TYPE_HNSW_SQ8);
        for (int id = 1; id <= 3; id++) {
            store.put(id, "第 " + id + " 篇关于 hnsw 的正文");
            dense.add(id, vector(id));
            sparse.add(id, "第 " + id + " 篇关于 hnsw 的正文");
        }
        assertEquals(3, sparse.size());

        controller.clear();

        assertEquals(VectorIndexManager.TYPE_HNSW_SQ8, dense.indexType(),
                "清空不该把索引精度换掉");
        assertEquals(0, dense.size());
        assertEquals(0, sparse.size(), "BM25 必须一起清掉");
        assertTrue(sparse.search("hnsw", 10).isEmpty(),
                "清空后 BM25 不能再搜到旧文档");
        assertEquals(0, store.count());
    }

    @Test
    @DisplayName("brute-force 索引清空后仍然是 brute-force")
    void clearKeepsBruteForce(@TempDir Path dir) {
        VectorSearchProperties properties = properties(dir);
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager dense = new VectorIndexManager(properties, store);
        SparseIndexManager sparse = new SparseIndexManager(store);
        DocumentController controller = new DocumentController(
                store, mock(SearchService.class), dense, sparse, properties, null);

        dense.reset(VectorIndexManager.TYPE_BRUTE_FORCE);
        store.put(1, "唯一的文档");
        dense.add(1, vector(1));
        sparse.add(1, "唯一的文档");

        controller.clear();

        assertEquals(VectorIndexManager.TYPE_BRUTE_FORCE, dense.indexType());
        assertEquals(0, dense.size());
        assertEquals(0, sparse.size());
        assertEquals(0, store.count());
    }
}
