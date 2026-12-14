package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.api.dto.SearchRequest;
import com.vectorsearch.api.dto.SearchResponse;
import com.vectorsearch.client.ModelServiceClient;
import com.vectorsearch.client.ModelServiceException;
import com.vectorsearch.config.AbstentionProperties;
import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Wave 2B 的两个服务层行为：
 * <ul>
 *   <li>hybrid 下模型服务故障自动降级为 BM25；纯 vector 必须继续 503；</li>
 *   <li>查询向量缓存命中时不重复调用模型；</li>
 *   <li>metadata 过滤从 SearchRequest 一直下推到稠密/稀疏索引。</li>
 * </ul>
 */
class SearchServiceDegradationTest {

    private static final int DIM = 8;

    private static final class StubClient extends ModelServiceClient {
        boolean fail;
        int embedCalls;
        final float[] vector;

        StubClient(VectorSearchProperties properties, boolean fail) {
            super(new ObjectMapper(), properties);
            this.fail = fail;
            this.vector = new float[DIM];
            this.vector[0] = 1f;
        }

        @Override
        public float[][] embed(List<String> texts) {
            embedCalls++;
            if (fail) {
                throw new ModelServiceException("model service down");
            }
            float[][] out = new float[texts.size()][];
            for (int i = 0; i < texts.size(); i++) {
                out[i] = vector.clone();
            }
            return out;
        }
    }

    private record Fixture(DocumentStore store, VectorIndexManager dense,
                           SparseIndexManager sparse, SearchService service,
                           StubClient client) {
    }

    private static VectorSearchProperties properties(boolean fallback, boolean cacheEnabled) {
        VectorSearchProperties.Search search = new VectorSearchProperties.Search(
                "hybrid", 50, 60, false, 20, 1.0, 1.0,
                0.05, 2000, cacheEnabled, 100, 60, fallback);
        return new VectorSearchProperties(
                null, 0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, "./target/test-index", 300, 50, "f32"),
                search, null, new VectorSearchProperties.Maintenance(false, 0.1));
    }

    private static Fixture fixture(boolean fallback, boolean cacheEnabled, boolean fail) {
        VectorSearchProperties properties = properties(fallback, cacheEnabled);
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager dense = new VectorIndexManager(properties, store);
        SparseIndexManager sparse = new SparseIndexManager(store);
        StubClient client = new StubClient(properties, fail);
        QueryEmbeddingCache cache = new QueryEmbeddingCache(
                cacheEnabled, 100, 60);
        SearchService service = new SearchService(
                client, dense, sparse, store, properties,
                new AbstentionProperties(false, null, null, null), cache);
        return new Fixture(store, dense, sparse, service, client);
    }

    private static SearchRequest request(String query, String mode,
                                         Map<String, List<String>> filters) {
        return new SearchRequest(query, 5, 50, mode, false, null, null, filters);
    }

    @Test
    @DisplayName("hybrid + 模型故障 -> 降级为 BM25，degraded 标记与原因")
    void hybridFallsBackToBm25() {
        Fixture f = fixture(true, false, true);
        f.store().put(1, "hnsw 向量检索");
        f.sparse().add(1, "hnsw 向量检索");

        SearchResponse response = f.service().search(request("hnsw", "hybrid", null));

        assertTrue(response.degraded());
        assertEquals("model_service_unavailable", response.degradedReason());
        assertEquals("bm25", response.mode());
        assertFalse(response.hits().isEmpty());
        assertEquals(1, response.hits().get(0).id());
    }

    @Test
    @DisplayName("纯 vector 模式模型故障必须抛 ModelServiceException，不能静默降级")
    void vectorModeDoesNotDegrade() {
        Fixture f = fixture(true, false, true);
        f.store().put(1, "hnsw 向量检索");
        f.sparse().add(1, "hnsw 向量检索");

        assertThrows(ModelServiceException.class,
                () -> f.service().search(request("hnsw", "vector", null)));
    }

    @Test
    @DisplayName("fallback-to-bm25=false 时 hybrid 也继续抛异常")
    void fallbackCanBeDisabled() {
        Fixture f = fixture(false, false, true);
        f.store().put(1, "hnsw 向量检索");
        f.sparse().add(1, "hnsw 向量检索");

        assertThrows(ModelServiceException.class,
                () -> f.service().search(request("hnsw", "hybrid", null)));
    }

    @Test
    @DisplayName("第二次相同查询命中缓存：embed 只调一次，timing.cacheHit=true")
    void queryEmbeddingCacheAvoidsSecondCall() {
        Fixture f = fixture(true, true, false);
        f.store().put(1, "缓存命中的文档");
        f.dense().add(1, new float[]{1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f});

        SearchResponse first = f.service().search(request("cache me", "vector", null));
        SearchResponse second = f.service().search(request("cache me", "vector", null));

        assertFalse(first.timing().cacheHit());
        assertTrue(second.timing().cacheHit());
        assertEquals(1, f.client().embedCalls, "缓存命中后不应再调用模型服务");
        assertEquals(first.hits().get(0).id(), second.hits().get(0).id());
    }

    @Test
    @DisplayName("metadata 过滤下推到稠密检索：只返回匹配文档")
    void metadataFilterReachesDenseSearch() {
        Fixture f = fixture(true, false, false);
        f.store().put(1, "java 文档", DocumentStore.DocMeta.of("a.md", 1L),
                Map.of("lang", "java"));
        f.store().put(2, "python 文档", DocumentStore.DocMeta.of("b.md", 1L),
                Map.of("lang", "python"));
        float[] vector = {1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f};
        f.dense().add(1, vector);
        f.dense().add(2, vector);

        SearchResponse response = f.service().search(
                request("q", "vector", Map.of("lang", List.of("java"))));

        assertEquals(1, response.hits().size());
        assertEquals(1, response.hits().get(0).id());
        assertEquals(Map.of("lang", "java"), response.hits().get(0).metadata());
    }

    @Test
    @DisplayName("metadata 过滤下推到 BM25：只返回匹配文档")
    void metadataFilterReachesSparseSearch() {
        Fixture f = fixture(true, false, false);
        f.store().put(1, "java hnsw", DocumentStore.DocMeta.of("a.md", 1L),
                Map.of("lang", "java"));
        f.store().put(2, "python hnsw", DocumentStore.DocMeta.of("b.md", 1L),
                Map.of("lang", "python"));
        f.sparse().add(1, "java hnsw");
        f.sparse().add(2, "python hnsw");

        SearchResponse response = f.service().search(
                request("hnsw", "bm25", Map.of("lang", List.of("python"))));

        assertEquals(1, response.hits().size());
        assertEquals(2, response.hits().get(0).id());
        assertEquals(Map.of("lang", "python"), response.hits().get(0).metadata());
    }
}
