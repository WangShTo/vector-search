package com.vectorsearch.service;

import com.vectorsearch.api.dto.IndexDocumentRequest;
import com.vectorsearch.api.dto.IndexResult;
import com.vectorsearch.api.dto.SearchHit;
import com.vectorsearch.api.dto.SearchRequest;
import com.vectorsearch.api.dto.SearchResponse;
import com.vectorsearch.client.ModelServiceClient;
import com.vectorsearch.client.ModelServiceException;
import com.vectorsearch.client.dto.RerankResponse;
import com.vectorsearch.config.AbstentionProperties;
import com.vectorsearch.config.VectorSearchProperties;
import com.vectorsearch.core.SearchResult;
import com.vectorsearch.core.DistanceMetrics;
import com.vectorsearch.core.fusion.RrfFusion;
import com.vectorsearch.core.hnsw.HnswIndex;
import com.vectorsearch.core.retrieval.AbstentionPolicy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.IntPredicate;

/**
 * 检索编排：文本 → 向量 / 词项 → 索引查询 → 融合 → 回填原文。
 *
 * <h2>三种检索模式</h2>
 * <table border="1">
 *   <caption>模式对比</caption>
 *   <tr><th>mode</th><th>用什么</th><th>要不要调模型</th><th>擅长</th></tr>
 *   <tr><td>{@code vector}</td><td>HNSW 稠密向量</td><td>要</td><td>语义泛化</td></tr>
 *   <tr><td>{@code bm25}</td><td>倒排 + BM25</td><td><b>不要</b></td><td>精确词匹配</td></tr>
 *   <tr><td>{@code hybrid}</td><td>两者 + RRF 融合</td><td>要</td><td>兼顾</td></tr>
 * </table>
 *
 * <p>暴露三种模式是为了能<b>公平对比</b> —— 只报"混合检索更好"是没说服力的，
 * 必须有单独的向量与 BM25 结果作为基准。
 *
 * <p>另外，{@code bm25} 模式<b>完全不调用模型服务</b>，所以它的端到端延迟
 * 比另外两种低一个数量级。这是一个很实用的降级路径：
 * 模型服务挂了的时候，检索还能以 BM25 模式工作，而不是整个不可用。
 */
@Service
public class SearchService {

    private static final Logger log = LoggerFactory.getLogger(SearchService.class);

    /** 只用稠密向量检索。 */
    public static final String MODE_VECTOR = "vector";
    /** 只用 BM25 稀疏检索。 */
    public static final String MODE_BM25 = "bm25";
    /** 两路融合。 */
    public static final String MODE_HYBRID = "hybrid";

    private final ModelServiceClient modelServiceClient;
    private final VectorIndexManager indexManager;
    private final SparseIndexManager sparseIndexManager;
    private final DocumentStore documentStore;
    private final VectorSearchProperties properties;
    private final AbstentionProperties abstentionProperties;
    private final QueryEmbeddingCache embeddingCache;

    @Autowired
    public SearchService(ModelServiceClient modelServiceClient,
                         VectorIndexManager indexManager,
                         SparseIndexManager sparseIndexManager,
                         DocumentStore documentStore,
                         VectorSearchProperties properties,
                         AbstentionProperties abstentionProperties,
                         QueryEmbeddingCache embeddingCache) {
        this.modelServiceClient = modelServiceClient;
        this.indexManager = indexManager;
        this.sparseIndexManager = sparseIndexManager;
        this.documentStore = documentStore;
        this.properties = properties;
        this.abstentionProperties = abstentionProperties;
        this.embeddingCache = embeddingCache;
    }

    /** 兼容旧测试/旧调用方：不启用查询缓存。 */
    public SearchService(ModelServiceClient modelServiceClient,
                         VectorIndexManager indexManager,
                         SparseIndexManager sparseIndexManager,
                         DocumentStore documentStore,
                         VectorSearchProperties properties,
                         AbstentionProperties abstentionProperties) {
        this(modelServiceClient, indexManager, sparseIndexManager, documentStore,
                properties, abstentionProperties,
                new QueryEmbeddingCache(false, 0, 0));
    }

    public SearchResponse search(SearchRequest request) {
        long start = System.nanoTime();

        String mode = normalizeMode(request.mode());
        int topK = request.topKOrDefault();

        boolean rerankRequested = request.rerank() != null
                ? request.rerank()
                : properties.search().rerankDefault();

        // 融合时两路各自要多召回一些，融合后才有足够的候选可挑。
        // 开了精排还要至少覆盖精排池，否则 reranker 只能给已入选的 topK 重排，
        // 无法把召回排名 topK 之后的候选提上来。
        int basePool = Math.max(topK, properties.search().candidatePool());
        int pool = rerankRequested ? Math.max(basePool, rerankPool(topK)) : basePool;

        int efSearch = request.efSearch() != null
                ? request.efSearch()
                : properties.index().efSearch();

        // 过滤 = 未删除 ∧ 来源 ∧ 多字段 metadata（AND across keys，OR across values）。
        // 三者合成一个按业务 id 判定的谓词，同时推给 HNSW 与 BM25。
        List<String> wantedSources = List.copyOf(request.sourceSet());
        Map<String, List<String>> filters = request.filterMap();
        boolean filtering = !wantedSources.isEmpty()
                || !filters.isEmpty()
                || documentStore.deletedCount() > 0;
        IntPredicate filter = filtering
                ? id -> documentStore.matchesFilters(id, wantedSources, filters)
                : null;
        int matchingCount = filtering
                ? documentStore.countMatchingLive(wantedSources, filters)
                : documentStore.count();
        double selectivity = selectivity(matchingCount);
        // 过滤会把候选池里的名额筛掉且不补回来，所以 ef 要按选择性放大
        int efEffective = effectiveEf(efSearch, pool, selectivity);

        List<SearchResult> denseHits = null;
        List<SearchResult> sparseHits = null;

        // BM25 模式不调模型 —— 这是它延迟低一个数量级的原因
        boolean needDense = MODE_VECTOR.equals(mode) || MODE_HYBRID.equals(mode);
        boolean needSparse = MODE_BM25.equals(mode) || MODE_HYBRID.equals(mode);

        // 把「编码」与「检索 + 融合 + 精排」分成两段计时：
        // 编码是跨进程调用，后面是本地计算与另一类模型调用，优化手段完全不同，
        // 混在一起报就没法定位瓶颈了。
        long embeddingEndsAt = start;
        boolean cacheHit = false;
        boolean degraded = false;
        String degradedReason = null;

        if (needDense) {
            String cacheKey = request.query().trim();
            float[] queryVector = embeddingCache.get(cacheKey);
            if (queryVector != null) {
                cacheHit = true;
                embeddingEndsAt = System.nanoTime();
            } else {
                try {
                    float[][] embedded = modelServiceClient.embed(List.of(request.query()));
                    if (embedded == null || embedded.length == 0 || embedded[0] == null) {
                        throw new ModelServiceException("模型服务返回了空向量");
                    }
                    // 缓存里只放归一化后的副本；HNSW 内部再归一化是幂等的
                    queryVector = DistanceMetrics.normalizedCopy(embedded[0]);
                    embeddingCache.put(cacheKey, queryVector);
                } catch (ModelServiceException e) {
                    if (MODE_HYBRID.equals(mode) && properties.search().fallbackToBm25()) {
                        // 混合模式的价值就是「模型挂了也还能用」；纯 vector 模式
                        // 不能静默降级，调用方明确要的是向量结果。
                        log.warn("模型服务不可用，hybrid 自动降级为 BM25: {}", e.getMessage());
                        mode = MODE_BM25;
                        needDense = false;
                        needSparse = true;
                        degraded = true;
                        degradedReason = "model_service_unavailable";
                        embeddingEndsAt = System.nanoTime();
                    } else {
                        throw e;
                    }
                }
                if (needDense) {
                    embeddingEndsAt = System.nanoTime();
                }
            }

            if (needDense) {
                denseHits = searchDense(
                        queryVector, pool, efEffective, filter,
                        filtering, matchingCount, selectivity);
            }
        }
        if (needSparse) {
            // 原生下推：BM25 在打分阶段就跳过不合格文档，不再「先取 2000 再筛」
            sparseHits = sparseIndexManager.search(request.query(), pool, filter);
        }
        long searchStart = embeddingEndsAt;

        // 拒答：在融合之前判，用两路的**原生分**。
        //
        // 顺序很关键：一旦融合，两路的量纲都被换成排名倒数，原始分数就消失了。
        // 而排名倒数（RRF）恰恰是判别力最差的信号 —— 实测 AUC 0.78，
        // 而余弦 0.92、BM25 0.90。所以必须在融合之前取分。
        SearchResponse.Abstention abstention = null;
        if (abstentionProperties.on()) {
            // null = 这一路根本没跑（例如 mode=vector 时没有 BM25）；
            // 0.0 = 跑了但一条都没命中。两者必须区分：hybrid 下 BM25 零命中
            // 应该以 0 分参与投票（or 规则会因此拒答），而不是被当成「缺席」跳过，
            // 否则 BM25 的反对票被静默吞掉。
            Float vectorTop1 = denseHits == null
                    ? null
                    : (denseHits.isEmpty() ? 0f : denseHits.get(0).score());
            Float bm25Top1 = sparseHits == null
                    ? null
                    : (sparseHits.isEmpty() ? 0f : sparseHits.get(0).score());
            AbstentionPolicy.Signals signals = new AbstentionPolicy.Signals(vectorTop1, bm25Top1);
            AbstentionPolicy.Decision decision = AbstentionPolicy.decide(
                    signals,
                    abstentionProperties.rule(),
                    abstentionProperties.vectorThreshold(),
                    abstentionProperties.bm25Threshold());
            abstention = new SearchResponse.Abstention(
                    decision.abstained(),
                    abstentionProperties.rule(),
                    decision.reason(),
                    signals.vectorTop1(),
                    signals.bm25Top1());
            if (decision.abstained()) {
                // 拒答 = 空结果，不是低分结果。
                // 返回十条「最像但都不像」的文档，用户会以为系统找到了，
                // 这比空结果糟得多 —— 错误要显式，不要静默。
                long end = System.nanoTime();
                return respond(request.query(), mode, false, List.of(),
                        start, embeddingEndsAt, searchStart, end, abstention,
                        cacheHit, degraded, degradedReason);
            }
        }

        // 第一阶段：召回 + 融合
        //
        // 这里故意按 pool（而不是 topK）来截断：被逻辑删除的文档仍然留在索引里，
        // 检索时要把它们过滤掉。如果一开始就只留 topK 条，删掉几篇之后
        // 结果就会不足 topK —— 先多留一些、过滤完再截断才对。
        //
        // 开了精排时要多留到 rerankCandidates：精排的意义就是从「召回排名靠后」的
        // 候选里挑出真正相关的。只留 topK 条，reranker 再强也只能给已入选的
        // topK 重新排序，没法把第 topK+1 名提上来。
        int collectLimit = Math.max(topK, rerankRequested ? rerankPool(topK) : topK);
        List<SearchResult> candidates = fuse(mode, denseHits, sparseHits, Math.max(topK, pool));
        List<SearchResult> results = new ArrayList<>(candidates.size());
        Set<Integer> seen = new HashSet<>();
        for (SearchResult candidate : candidates) {
            if (documentStore.isDeleted(candidate.id()) || !seen.add(candidate.id())) {
                continue;
            }
            results.add(candidate);
            if (results.size() >= collectLimit) {
                break;
            }
        }

        // 第二阶段：精排
        boolean reranked = false;
        if (rerankRequested && results.size() > 1) {
            try {
                results = applyRerank(request.query(), results, topK);
                reranked = true;
            } catch (ModelServiceException e) {
                // 精排是增强而不是必需：模型服务挂了也应该把召回结果返回去，
                // 而不是整个查询失败。降级会体现在响应里的 reranked=false。
                log.warn("精排失败，返回未精排的结果: {}", e.getMessage());
            }
        }
        long end = System.nanoTime();

        return respond(request.query(), mode, reranked, results,
                start, embeddingEndsAt, searchStart, end, abstention,
                cacheHit, degraded, degradedReason);
    }

    /**
     * 稠密召回：低选择性过滤直接走精确 SIMD 线性扫描，否则走带过滤的图遍历。
     *
     * <p>阈值来自配置：合格文档数少（<= maxDocs）或占比低（<= selectivity）时，
     * 全表扫描的计算量比图遍历还小，而且 recall 是 100%。
     */
    private List<SearchResult> searchDense(float[] query, int pool, int efEffective,
                                           IntPredicate filter, boolean filtering,
                                           int matchingCount, double selectivity) {
        boolean exactScan = filtering
                && filter != null
                && (matchingCount <= properties.search().filterLinearScanMaxDocs()
                    || selectivity <= properties.search().filterLinearScanSelectivity())
                && indexManager.index() instanceof HnswIndex;
        if (exactScan) {
            return ((HnswIndex) indexManager.index()).exactFilteredSearch(query, pool, filter);
        }
        return indexManager.search(query, pool, efEffective, filter);
    }

    /**
     * 二阶段精排：用 cross-encoder 对候选重新打分。
     *
     * <p><b>为什么值得多花这一百多毫秒</b>：向量检索是双塔结构，
     * 查询和文档<b>各自独立</b>编码成向量再算内积 —— 编码时两者没见过彼此，
     * 细粒度的语义交互全部丢失。cross-encoder 把 (查询, 文档) 拼在一起送进模型，
     * 能做完整的注意力交互，精度明显更高。
     *
     * <p>代价是它没法预先建索引：每来一个查询，都要对每个候选跑一次前向。
     * 所以必须先由召回阶段把候选压到几十条，这就是两阶段检索的分工。
     *
     * @return 精排后的结果；候选不足时原样返回
     */
    /** 单次精排的硬上限：cross-encoder 是逐条前向，200 条已经是一秒级的操作。 */
    private static final int MAX_RERANK_CANDIDATES = 200;

    /**
     * 精排候选数：取「topK」与「配置的 rerank-candidates」的较大者，再封顶。
     *
     * <p>取 max 而不是直接取配置值：topK 大于配置时，如果只精排配置值时那 topK 条
     * 根本凑不出来；封顶则防止配置误写成 100000 时一次查询把服务打挂。
     */
    private int rerankPool(int topK) {
        return Math.min(MAX_RERANK_CANDIDATES,
                Math.max(topK, properties.search().rerankCandidates()));
    }

    private List<SearchResult> applyRerank(String query, List<SearchResult> candidates, int topK) {
        int pool = Math.min(candidates.size(), rerankPool(topK));
        if (pool <= 0) {
            return candidates;
        }
        List<SearchResult> head = candidates.subList(0, pool);

        List<String> texts = new ArrayList<>(pool);
        for (SearchResult candidate : head) {
            // 原文缺失时用空串：reranker 会给它很低的分数，自然排到后面去，
            // 比直接跳过更可预测
            texts.add(documentStore.get(candidate.id()).orElse(""));
        }

        // 让 reranker 把候选池里所有候选都排一遍（而不是只要 topK），
        // 这样候选不足 topK 时也不会丢结果
        List<RerankResponse.Item> ranked = modelServiceClient.rerank(query, texts, pool);
        if (ranked.isEmpty()) {
            // 空结果说明这次精排没有产生任何可用排序。抛出去让上层走降级路径
            //（reranked=false），而不是把未精排的候选伪装成精排结果。
            throw new ModelServiceException("reranker 未返回任何结果");
        }

        List<SearchResult> reranked = new ArrayList<>(ranked.size());
        Set<Integer> rerankedIds = new HashSet<>();
        for (RerankResponse.Item item : ranked) {
            if (item.index() < 0 || item.index() >= head.size()) {
                continue;
            }
            SearchResult source = head.get(item.index());
            if (!rerankedIds.add(source.id())) {
                continue;
            }
            // 分数换成 cross-encoder 的相关性分数 —— 与余弦相似度、RRF 分数
            // 都不是一个量纲，所以响应里用 reranked 标记区分
            reranked.add(new SearchResult(source.id(), item.score()));
        }
        reranked.sort(java.util.Comparator
                .comparingDouble(SearchResult::score).reversed()
                .thenComparingInt(SearchResult::id));

        // 绝不把「没进精排池的尾巴」原样接在后面。
        // 那会让同一个响应里同时出现 cross-encoder 分数（如 -2.3）和
        // RRF/余弦分数（如 0.031 / 0.82），前端按分数排序时尾巴反而排到前面，
        // 而且调用方无法从字段上区分哪条是哪种量纲。宁可少返回。
        return reranked.size() > topK
                ? new ArrayList<>(reranked.subList(0, topK))
                : reranked;
    }

    /**
     * 按模式决定融合方式。
     *
     * <p>hybrid 用加权 RRF，权重来自配置（默认 1.0 / 1.0，与等权完全等价）。
     * 为什么需要权重见 {@link RrfFusion#fuse(List, double[], int, int)}。
     */
    private List<SearchResult> fuse(String mode,
                                    List<SearchResult> denseHits,
                                    List<SearchResult> sparseHits,
                                    int topK) {
        List<SearchResult> fused = switch (mode) {
            case MODE_VECTOR -> denseHits;
            case MODE_BM25 -> sparseHits;
            default -> RrfFusion.fuse(
                    Arrays.asList(denseHits, sparseHits),
                    properties.search().fusionWeights(),
                    topK,
                    properties.search().rrfK());
        };
        if (fused == null) {
            return List.of();
        }
        // 单路模式是按 pool 召回的，融合结果也可能超过 topK，这里统一截断
        return fused.size() > topK ? new ArrayList<>(fused.subList(0, topK)) : fused;
    }

    /** 过滤检索允许的最大 ef。再大就接近全图扫描了，不如换策略。 */
    private static final int MAX_EFFECTIVE_EF = 4096;

    /**
     * 把「未删除」与「来源」合成一个按 id 判的谓词。
     *
     * <p><b>删除为什么也要推下去</b>：逻辑删除只往 {@code DocumentStore} 记一个 id，
     * 向量和倒排表都还在。如果等结果回来才筛，被删掉的文档照样占着 ef 预算里的名额，
     * 而且是「占了还不补」—— 删得越多，活节点的召回越差，直到有人手动压实。
     * 推下去之后删除和来源过滤走同一条路：死节点在遍历时就被跳过。
     *
     * <p>为什么来源不塞进索引：索引只管向量和 id，来源是业务属性。
     * 让索引通过谓词来问「这个 id 合不合格」，职责就分清了 ——
     * 明天要按时间、按标签过滤，索引一行都不用改。
     *
     * <p>只在真有墓碑时才包一层删除判断：没有墓碑时保持 {@code null}，
     * 检索路径上一次额外的 map 查找都不做。
     */
    private java.util.function.IntPredicate liveFilter(Set<String> wanted) {
        java.util.function.IntPredicate source = sourceFilter(wanted);
        if (documentStore.deletedCount() == 0) {
            return source;
        }
        java.util.function.IntPredicate alive = id -> !documentStore.isDeleted(id);
        return source == null ? alive : id -> alive.test(id) && source.test(id);
    }

    private java.util.function.IntPredicate sourceFilter(Set<String> wanted) {
        if (wanted == null || wanted.isEmpty()) {
            return null;
        }
        // 集合只读、查询期间不变，可以安全地在检索线程里共享
        Set<String> snapshot = Set.copyOf(wanted);
        return id -> snapshot.contains(documentStore.sourceOf(id));
    }

    /**
     * 选择性 = 合格条目数 / 索引条目数（含墓碑）。
     *
     * <p>分母用 {@code totalCount()} 而不是存活文档数：索引遍历时采到的是
     * 索引里的条目，墓碑也是条目之一，只不过过不了谓词。用存活数会把选择性
     * 系统性高估 —— 墓碑越多偏得越厉害，方向恰好是「ef 给小」。
     */
    private double selectivity(int matchingCount) {
        int population = documentStore.totalCount();
        if (population <= 0) {
            return 1.0;
        }
        return Math.min(1.0, (double) matchingCount / population);
    }

    /**
     * 带过滤的检索该用多大 ef。
     *
     * <p>结论来自实测（回归用例 {@code FilteredRetrievalTest}）：过滤会把候选池里的名额
     * 筛掉而<b>不补回来</b>。1% 选择性下 ef=50 平均只回 0.7 条、recall 0.07；
     * 把 ef 放大到 k/选择性 —— 即「保证池子里大约有 k 个合格候选」——
     * recall 回到 0.94，而且比「不过滤、只放大返回池」更快。
     */
    private int effectiveEf(int baseEf, int k, double selectivity) {
        if (selectivity >= 1.0) {
            return baseEf;
        }
        double needed = Math.ceil(k / Math.max(selectivity, 1e-6));
        return (int) Math.min(Math.max(baseEf, needed), MAX_EFFECTIVE_EF);
    }

    /**
     * BM25 没有 ef 可放大 —— 倒排表是按词直接查的，不存在「遍历深度」这个旋钮，
     * 只能多取一些再筛。它的单次开销在亚毫秒级，多取是划算的。
     */
    private int sparsePool(int pool, double selectivity) {
        double needed = Math.ceil(pool / Math.max(selectivity, 1e-6));
        int capped = (int) Math.min(needed, 2000);
        return Math.max(pool, capped);
    }

    private SearchResponse respond(String query,
                                   String mode,
                                   boolean reranked,
                                   List<SearchResult> results,
                                   long start,
                                   long embeddingEndsAt,
                                   long searchStart,
                                   long end,
                                   SearchResponse.Abstention abstention,
                                   boolean cacheHit,
                                   boolean degraded,
                                   String degradedReason) {
        List<SearchHit> hits = new ArrayList<>(results.size());
        for (SearchResult result : results) {
            hits.add(new SearchHit(
                    result.id(),
                    result.score(),
                    documentStore.get(result.id()).orElse(null),
                    documentStore.customMetadataOf(result.id())));
        }
        return new SearchResponse(
                query,
                mode,
                reranked,
                hits,
                indexManager.indexType(),
                new SearchResponse.Timing(
                        toMillis(embeddingEndsAt - start),
                        toMillis(end - searchStart),
                        toMillis(end - start),
                        cacheHit),
                abstention,
                degraded,
                degradedReason);
    }

    /**
     * 批量写入。
     *
     * <p>整批一次 embedding 调用是关键 —— 逐条调用时，10 万条文档就是
     * 10 万次网络往返，光 TCP/HTTP 开销就能把整个灌库过程拖垮。
     *
     * <p>同时写入两路索引：稠密向量进 HNSW，原文进 BM25 倒排表。
     */
    public IndexResult index(List<IndexDocumentRequest> documents) {
        return index(documents, DocumentStore.DocMeta.unknown());
    }

    /**
     * 批量写入，并给这一批文档打上同样的元数据。
     *
     * <p>一批文档来自同一次上传，所以共用一份来源信息 —— 切块会让一篇文件
     * 变成很多条记录，但它们的来源是同一个文件名。
     */
    public IndexResult index(List<IndexDocumentRequest> documents, DocumentStore.DocMeta meta) {
        long start = System.nanoTime();
        if (documents == null || documents.isEmpty()) {
            return new IndexResult(0, indexManager.size(), properties.index().dimension(), 0L, 0L);
        }

        // 1) 先校验，再调模型，最后才动存储。
        //    原实现是「边校验边写入」：第 3 条 id 为 null 时，前 2 条已经进了
        //    DocumentStore 和两个索引，整批却返回 400 —— 库里留下半批数据。
        List<IndexDocumentRequest> accepted = new ArrayList<>(documents.size());
        Set<Integer> ids = new HashSet<>();
        for (IndexDocumentRequest document : documents) {
            if (document == null) {
                throw new IllegalArgumentException("文档不能为 null");
            }
            if (document.id() == null) {
                throw new IllegalArgumentException("文档 id 不能为空");
            }
            if (document.text() == null || document.text().isBlank()) {
                throw new IllegalArgumentException("文档 " + document.id() + " 的 text 不能为空");
            }
            if (!ids.add(document.id())) {
                // 同一批里同 id 出现两次：后一条会覆盖前一条，但两条都会被 embedding，
                // 语义上到底是「更新」还是「重复提交」无法区分，直接拒绝更安全
                throw new IllegalArgumentException("同一批文档里 id 重复: " + document.id());
            }
            accepted.add(document);
        }

        List<String> texts = new ArrayList<>(accepted.size());
        for (IndexDocumentRequest document : accepted) {
            texts.add(document.text());
        }

        // 2) 编码（跨进程调用）也在任何写入之前。失败时存储完全没被碰过。
        float[][] vectors = modelServiceClient.embed(texts);
        long afterEmbedding = System.nanoTime();

        if (vectors == null || vectors.length != accepted.size()) {
            throw new IllegalArgumentException(String.format(
                    "模型返回的向量条数(%s)与文档条数(%d)不一致",
                    vectors == null ? "null" : vectors.length, accepted.size()));
        }
        int dimension = properties.index().dimension();
        for (int i = 0; i < vectors.length; i++) {
            float[] vector = vectors[i];
            if (vector == null || vector.length != dimension) {
                throw new IllegalArgumentException(String.format(
                        "第 %d 条文档的向量维度不匹配：期望 %d，实际 %s",
                        i, dimension, vector == null ? "null" : vector.length));
            }
            for (float value : vector) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("第 " + i + " 条文档的向量包含 NaN/Infinity");
                }
            }
        }

        // 3) 全部校验通过之后才落库。重复 id 的替换语义由三条存储各自保证：
        //    DocumentStore 原子替换原文与元数据、HnswIndex 原地更新节点、
        //    Bm25Index 把旧版本标成 superseded。
        for (int i = 0; i < accepted.size(); i++) {
            IndexDocumentRequest document = accepted.get(i);
            // 每条自带的来源优先：整批可能来自不同文件（切好块的语料就是这样）。
            // 没带就退回请求级的来源，再没有就是「未标注」。
            DocumentStore.DocMeta documentMeta =
                    document.source() == null || document.source().isBlank()
                            ? meta
                            : DocumentStore.DocMeta.of(document.source(), meta.importedAt());
            documentStore.put(document.id(), document.text(), documentMeta,
                    document.metadata());
            indexManager.add(document.id(), vectors[i]);
            sparseIndexManager.add(document.id(), document.text());
        }

        long afterIndex = System.nanoTime();
        return new IndexResult(
                accepted.size(),
                indexManager.size(),
                dimension,
                toMillis(afterEmbedding - start),
                toMillis(afterIndex - afterEmbedding));
    }

    private String normalizeMode(String mode) {
        String effective = mode == null || mode.isBlank()
                ? properties.search().defaultMode()
                : mode.trim().toLowerCase(Locale.ROOT);
        // 未识别的 mode 直接报错。原来会静默落到 fuse() 的 default 分支
        //（即 hybrid），用户以为在跑 vector，实际多调了一路 BM25。
        return switch (effective) {
            case MODE_VECTOR, MODE_BM25, MODE_HYBRID -> effective;
            default -> throw new IllegalArgumentException(
                    "mode 只能是 vector / bm25 / hybrid，实际是 " + mode);
        };
    }

    private long toMillis(long nanos) {
        return nanos / 1_000_000;
    }
}
