package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.api.dto.IndexDocumentRequest;
import com.vectorsearch.api.dto.SearchRequest;
import com.vectorsearch.api.dto.SearchResponse;
import com.vectorsearch.client.ModelServiceClient;
import com.vectorsearch.config.AbstentionProperties;
import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 批量写入的「先校验、后落库」与重复 id 语义。
 *
 * <p>原实现边校验边写入：第 3 条不合法时，前 2 条已经进了 DocumentStore 和两个索引，
 * 整批却返回 400。库里留下半批数据，而且没有事务可以回滚。
 *
 * <p>重复 id 也必须只保留一份：HNSW 里两个同 id 节点会让检索结果重复，
 * RRF 融合又把这两条当成两个独立候选。BM25 的旧倒排记录不能物理删除，
 * 但必须标记成 superseded 不参与打分。
 */
class SearchServiceIndexTest {

    private static final int DIM = 8;

    private static final class StubClient extends ModelServiceClient {

        private final int vectorLength;
        private final float[] vector;
        int embedCalls;

        StubClient(VectorSearchProperties properties, int vectorLength, float[] vector) {
            super(new ObjectMapper(), properties);
            this.vectorLength = vectorLength;
            this.vector = vector;
        }

        @Override
        public float[][] embed(List<String> texts) {
            embedCalls++;
            float[][] vectors = new float[texts.size()][];
            for (int i = 0; i < texts.size(); i++) {
                float[] copy = new float[vectorLength];
                System.arraycopy(vector, 0, copy, 0, Math.min(vector.length, vectorLength));
                vectors[i] = copy;
            }
            return vectors;
        }
    }

    private record Fixture(DocumentStore store,
                           VectorIndexManager dense,
                           SparseIndexManager sparse,
                           SearchService service,
                           StubClient client) {
    }

    private static VectorSearchProperties properties() {
        return new VectorSearchProperties(
                null,
                0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, "./target/test-index", 300, 50, "f32"),
                new VectorSearchProperties.Search("vector", 50, 60, false, 20, 1.0, 1.0),
                null,
                new VectorSearchProperties.Maintenance(false, 0.1));
    }

    private static Fixture fixture() {
        return fixture(DIM);
    }

    private static Fixture fixture(int vectorLength) {
        VectorSearchProperties properties = properties();
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager dense = new VectorIndexManager(properties, store);
        SparseIndexManager sparse = new SparseIndexManager(store);
        float[] vector = new float[DIM];
        vector[0] = 1f;
        StubClient client = new StubClient(properties, vectorLength, vector);
        SearchService service = new SearchService(
                client, dense, sparse, store, properties,
                new AbstentionProperties(false, null, null, null));
        return new Fixture(store, dense, sparse, service, client);
    }

    @Test
    @DisplayName("重复 id 再索引：只保留一份，文本和向量都被替换")
    void reindexKeepsSingleEntry() {
        Fixture fixture = fixture();

        fixture.service().index(List.of(new IndexDocumentRequest(7, "旧内容")));
        fixture.service().index(List.of(new IndexDocumentRequest(7, "新内容")));

        assertEquals(1, fixture.store().count(), "同一个 id 不能变成两篇");
        assertEquals(3, fixture.store().totalCharacters(), "旧长度必须被替换而不是叠加");
        assertEquals(1, fixture.dense().size(), "HNSW 里不能有两个同 id 节点");

        SearchResponse response = fixture.service().search(new SearchRequest(
                "q", 10, 50, "vector", false, null, null));
        assertEquals(1, response.hits().size(), "检索结果不能出现重复 id");
        assertEquals(7, response.hits().get(0).id());
        assertEquals("新内容", response.hits().get(0).text());

        // BM25 的旧版本留在倒排表里，但必须被 superseded 跳过
        var sparseHits = fixture.sparse().search("新内容", 10);
        assertEquals(1, sparseHits.size(), "BM25 不能返回同一 id 的旧版本");
        assertEquals(7, sparseHits.get(0).id());
    }

    @Test
    @DisplayName("校验失败时完全不碰存储，也不调用模型")
    void invalidBatchDoesNotMutateAnything() {
        Fixture fixture = fixture();

        assertThrows(IllegalArgumentException.class, () -> fixture.service().index(List.of(
                new IndexDocumentRequest(1, "合法文本"),
                new IndexDocumentRequest(null, "缺少 id"))));

        assertEquals(0, fixture.store().count());
        assertEquals(0, fixture.dense().size());
        assertEquals(0, fixture.sparse().size());
        assertEquals(0, fixture.client().embedCalls,
                "校验失败必须发生在 embedding 之前");
    }

    @Test
    @DisplayName("同一批里 id 重复 -> 拒绝，且不写入")
    void duplicateIdsInOneBatchRejected() {
        Fixture fixture = fixture();

        assertThrows(IllegalArgumentException.class, () -> fixture.service().index(List.of(
                new IndexDocumentRequest(1, "第一条"),
                new IndexDocumentRequest(1, "第二条"))));

        assertEquals(0, fixture.store().count());
        assertEquals(0, fixture.dense().size());
    }

    @Test
    @DisplayName("模型返回的向量维度不对 -> 拒绝，且不写入")
    void wrongVectorDimensionRejectedBeforeWrite() {
        Fixture fixture = fixture(DIM - 1);

        assertThrows(IllegalArgumentException.class,
                () -> fixture.service().index(List.of(new IndexDocumentRequest(1, "文本"))));

        assertEquals(0, fixture.store().count());
        assertEquals(0, fixture.dense().size());
        assertEquals(0, fixture.sparse().size());
        assertEquals(1, fixture.client().embedCalls, "已经调用过模型，但写入被拦下");
    }

    @Test
    @DisplayName("未知 mode 抛 IllegalArgumentException，而不是静默退化成 hybrid")
    void unknownModeRejected() {
        Fixture fixture = fixture();

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> fixture.service().search(new SearchRequest(
                        "q", 5, 50, "vectors", false, null, null)));

        assertTrue(error.getMessage().contains("vector / bm25 / hybrid"));
        assertEquals(0, fixture.client().embedCalls);
    }
}
