package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorsearch.api.dto.IndexDocumentRequest;
import com.vectorsearch.api.dto.SearchRequest;
import com.vectorsearch.api.dto.SearchResponse;
import com.vectorsearch.client.ModelServiceClient;
import com.vectorsearch.client.dto.RerankResponse;
import com.vectorsearch.config.AbstentionProperties;
import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 精排候选池与拒答边界的回归测试。
 *
 * <p>两个 bug 都出在「边界」上：
 * <ul>
 *   <li>召回只留 topK 条，reranker 再强也只能给这 topK 重排，
 *       排第 topK+1 的相关文档永远上不来；</li>
 *   <li>BM25 零命中时传 null（等于「这一路没跑」），hybrid 下它的反对票
 *       被静默跳过，本该拒答的查询返回了一堆向量噪声。</li>
 * </ul>
 */
class SearchServiceRerankTest {

    private static final int DIM = 8;

    /** 可定制的假模型服务：向量固定、rerank 由测试决定。 */
    private static final class StubClient extends ModelServiceClient {

        private final float[] queryVector;
        private final java.util.function.Function<List<String>, List<RerankResponse.Item>> reranker;
        private final AtomicReference<List<String>> lastRerankTexts = new AtomicReference<>();
        private int rerankCalls;
        private int lastPool;

        StubClient(VectorSearchProperties properties, float[] queryVector,
                   java.util.function.Function<List<String>, List<RerankResponse.Item>> reranker) {
            super(new ObjectMapper(), properties);
            this.queryVector = queryVector;
            this.reranker = reranker;
        }

        @Override
        public float[][] embed(List<String> texts) {
            return new float[][]{queryVector.clone()};
        }

        @Override
        public List<RerankResponse.Item> rerank(String query, List<String> documents, int topN) {
            rerankCalls++;
            lastPool = topN;
            lastRerankTexts.set(List.copyOf(documents));
            return reranker.apply(documents);
        }

        List<String> rerankedTexts() {
            return lastRerankTexts.get();
        }
    }

    private record Fixture(DocumentStore store,
                           VectorIndexManager dense,
                           SparseIndexManager sparse,
                           SearchService service,
                           StubClient client) {
    }

    private static VectorSearchProperties properties(int candidatePool, int rerankCandidates) {
        return new VectorSearchProperties(
                null,
                0,
                new VectorSearchProperties.Index(
                        DIM, 8, 100, 50, "./target/test-index", 300, 50, "f32"),
                new VectorSearchProperties.Search(
                        "hybrid", candidatePool, 60, true, rerankCandidates, 1.0, 1.0),
                null,
                new VectorSearchProperties.Maintenance(false, 0.1));
    }

    private static AbstentionProperties abstentionOff() {
        return new AbstentionProperties(false, null, null, null);
    }

    private static Fixture fixture(VectorSearchProperties properties,
                                   float[] queryVector,
                                   java.util.function.Function<List<String>, List<RerankResponse.Item>> reranker,
                                   AbstentionProperties abstention) {
        DocumentStore store = new DocumentStore(new ObjectMapper());
        VectorIndexManager dense = new VectorIndexManager(properties, store);
        SparseIndexManager sparse = new SparseIndexManager(store);
        StubClient client = new StubClient(properties, queryVector, reranker);
        SearchService service = new SearchService(
                client, dense, sparse, store, properties, abstention);
        return new Fixture(store, dense, sparse, service, client);
    }

    private static float[] basis(int index) {
        float[] vector = new float[DIM];
        vector[index % DIM] = 1f;
        return vector;
    }

    private static int idOf(String text) {
        return Integer.parseInt(text.substring("doc-".length()));
    }

    @Test
    @DisplayName("召回排名 topK 之外的候选能被精排提进 topK")
    void rerankerPromotesCandidateBeyondTopK() {
        VectorSearchProperties properties = properties(10, 5);
        float[] query = basis(0);
        Fixture fixture = fixture(properties, query,
                documents -> List.of(
                        // 故意把候选池里的第 5 条（下标 4）排到第一
                        new RerankResponse.Item(4, 9.0f),
                        new RerankResponse.Item(0, 1.0f)),
                abstentionOff());

        for (int id = 1; id <= 6; id++) {
            fixture.store().put(id, "doc-" + id);
            fixture.dense().add(id, basis(id - 1));
        }

        SearchRequest request = new SearchRequest(
                "q", 2, 50, "vector", true, null, null);
        SearchResponse response = fixture.service().search(request);

        assertTrue(response.reranked());
        assertEquals(2, response.hits().size());
        // 原来的 topK=2 只会把 doc-1、doc-2 交给 reranker；现在必须把
        // 召回第 5 名的候选也送进去，并且它能被提到第一
        assertEquals(5, fixture.client().lastPool,
                "精排池 = min(候选数, max(topK, rerankCandidates))");
        String promotedText = fixture.client().rerankedTexts().get(4);
        assertEquals(idOf(promotedText), response.hits().get(0).id(),
                "reranker 排第一的候选必须真的出现在结果第一");
        assertEquals(9.0f, response.hits().get(0).score(), 1e-6);
    }

    @Test
    @DisplayName("reranker 只返回部分候选时，结果不拼接未精排的尾巴")
    void noMixedScaleTailWhenRerankerReturnsFewerItems() {
        VectorSearchProperties properties = properties(10, 5);
        float[] query = basis(0);
        Fixture fixture = fixture(properties, query,
                documents -> List.of(
                        new RerankResponse.Item(0, -2.5f),
                        new RerankResponse.Item(1, -3.5f)),
                abstentionOff());

        for (int id = 1; id <= 10; id++) {
            fixture.store().put(id, "doc-" + id);
            fixture.dense().add(id, basis(id - 1));
        }

        SearchResponse response = fixture.service().search(new SearchRequest(
                "q", 3, 50, "vector", true, null, null));

        assertEquals(2, response.hits().size(),
                "只有 2 条被精排，就只返回 2 条；不能拿 RRF/余弦结果的尾巴凑数");
        for (var hit : response.hits()) {
            assertTrue(hit.score() < 0,
                    "结果里出现非负分，说明混进了未精排的余弦分数: " + hit.score());
        }
    }

    @Test
    @DisplayName("hybrid 下 BM25 零命中以 0.0 参与投票 -> or 规则拒答")
    void hybridBm25ZeroHitsVotesToAbstain() {
        VectorSearchProperties properties = properties(10, 20);
        Fixture fixture = fixture(properties, basis(0),
                documents -> List.of(),
                new AbstentionProperties(true, "or", 0.55, 8.0));

        fixture.store().put(1, "doc-1");
        fixture.dense().add(1, basis(0));
        // BM25 索引为空：这一路“跑了但零命中”

        SearchResponse response = fixture.service().search(new SearchRequest(
                "q", 5, 50, "hybrid", false, null, null));

        assertNotNull(response.abstention());
        assertTrue(response.abstention().abstained(),
                "BM25 零命中必须是反对票，而不是被当成‘这一路没跑’");
        assertEquals(0.0f, response.abstention().bm25Top1(), 1e-6);
        assertTrue(response.abstention().reason().contains("bm25"));
        assertTrue(response.hits().isEmpty());
    }

    @Test
    @DisplayName("mode=vector 时 BM25 没跑，bm25Top1 保持 null（与 0.0 区分）")
    void vectorModeLeavesBm25SignalNull() {
        VectorSearchProperties properties = properties(10, 20);
        Fixture fixture = fixture(properties, basis(0),
                documents -> List.of(),
                new AbstentionProperties(true, "or", 0.55, 8.0));

        fixture.store().put(1, "doc-1");
        fixture.dense().add(1, basis(0));

        SearchResponse response = fixture.service().search(new SearchRequest(
                "q", 5, 50, "vector", false, null, null));

        assertNotNull(response.abstention());
        assertFalse(response.abstention().abstained());
        assertNull(response.abstention().bm25Top1(), "这一路根本没跑，必须是 null");
        assertEquals(1, response.hits().size());
    }

    @Test
    @DisplayName("bm25 阈值=0 时，BM25 命中不能被拒成 no_candidates")
    void disabledBm25VoteStillReturnsHits() {
        VectorSearchProperties properties = properties(10, 20);
        Fixture fixture = fixture(properties, basis(0),
                documents -> List.of(),
                new AbstentionProperties(true, "or", 0.55, 0.0));

        fixture.store().put(10, "hnsw 分层图 向量检索 原理");
        fixture.sparse().add(10, "hnsw 分层图 向量检索 原理");

        SearchResponse response = fixture.service().search(new SearchRequest(
                "hnsw", 5, 50, "bm25", false, null, null));

        assertNotNull(response.abstention());
        assertFalse(response.abstention().abstained(),
                "关掉 BM25 投票不等于关掉整个功能");
        assertTrue(response.abstention().bm25Top1() > 0);
        assertEquals(1, response.hits().size());
        assertEquals(10, response.hits().get(0).id());
    }
}
