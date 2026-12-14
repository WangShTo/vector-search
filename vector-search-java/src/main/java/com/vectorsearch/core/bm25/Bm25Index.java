package com.vectorsearch.core.bm25;

import com.vectorsearch.core.SearchResult;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.IntPredicate;

/**
 * BM25 稀疏检索 —— 从零实现，倒排索引 + 词频饱和 + 文档长度归一化。
 *
 * <h2>为什么向量检索之外还要 BM25</h2>
 * 两者擅长的是<b>不同</b>的东西，这正是混合检索存在的理由：
 *
 * <table border="1">
 *   <caption>互补性</caption>
 *   <tr><th></th><th>向量检索（稠密）</th><th>BM25（稀疏）</th></tr>
 *   <tr><td>擅长</td><td>语义泛化："内存回收" ≈ "垃圾回收"</td>
 *       <td>精确匹配：标识符、型号、错误码、人名</td></tr>
 *   <tr><td>不擅长</td><td>没见过的新词、专有名词；字面精确匹配</td>
 *       <td>同义替换、换一种说法</td></tr>
 *   <tr><td>失败模式</td><td>查询里的罕见词被"平均"掉</td>
 *       <td>用户换了说法就完全找不到</td></tr>
 * </table>
 *
 * <p>所以生产上的搜索引擎几乎都是两者混用 —— Elasticsearch、Qdrant、
 * Weaviate 都提供 hybrid 模式。
 *
 * <h2>BM25 公式</h2>
 * <pre>
 *   score(q, d) = Σ_{t∈q} IDF(t) · tf·(k1+1) / (tf + k1·(1 - b + b·dl/avgdl))
 *
 *   IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
 * </pre>
 *
 * <p>三个部分各自解决一个问题：
 * <ul>
 *   <li><b>IDF</b>：越罕见的词权重越高。「的」出现在所有文档里，几乎没贡献；
 *       「efSearch」只出现在少数文档里，命中它就该大幅加分。</li>
 *   <li><b>tf 饱和（k1）</b>：一个词出现 100 次不该比出现 10 次重要 10 倍。
 *       这个分式随 tf 增长但收敛到 (k1+1)，避免长文档靠堆词刷分。</li>
 *   <li><b>长度归一化（b）</b>：长文档天然包含更多词，命中概率更高，
 *       要按 dl/avgdl 打折。</li>
 * </ul>
 *
 * <p>参数取业界常用的 k1=1.2、b=0.75，不在这里调参 ——
 * 它们对最终效果的影响远小于分词质量。
 *
 * <h2>并发模型</h2>
 * 建索引加写锁、检索加读锁，和向量索引保持一致。
 * <b>打分累加器是查询内的局部变量</b>，不是共享数组 ——
 * 否则又会变成读路径写共享状态，重演线程本地的那个问题。
 */
public class Bm25Index {

    /** 词频饱和参数。越大越接近"线性 tf"，越小越早饱和。 */
    private static final double K1 = 1.2;

    /** 文档长度归一化强度。0 = 不归一化，1 = 完全归一化。 */
    private static final double B = 0.75;

    private static final int INITIAL_DOC_CAPACITY = 256;

    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    /** 线程本地的打分/落戳/top-k 缓冲，跨查询复用，不产生每 posting 的装箱。 */
    private final ThreadLocal<Bm25Scratch> scratch = ThreadLocal.withInitial(Bm25Scratch::new);

    /** term -> 倒排表。 */
    private final Map<String, PostingList> postings = new HashMap<>();

    // ---------- 扁平存储：内部 doc 号 -> 业务 id / 文档长度 ----------
    private int[] externalIds = new int[INITIAL_DOC_CAPACITY];
    private int[] docLengths = new int[INITIAL_DOC_CAPACITY];
    /** 同一个业务 id 只保留最新一次写入的内部 doc 号。 */
    private final Map<Integer, Integer> latestDoc = new HashMap<>();
    /** 被同 id 新版本取代的旧内部 doc；检索时跳过，相当于逻辑删除。 */
    private boolean[] superseded = new boolean[INITIAL_DOC_CAPACITY];
    private int docCount;
    private long totalTokens;

    /** 倒排表：与 doc 平铺的两个 int 数组，避免每条 posting 一个对象。 */
    private static final class PostingList {
        int[] docIds = new int[4];
        int[] termFreqs = new int[4];
        int size;

        void add(int docId, int termFreq) {
            if (size == docIds.length) {
                int newCapacity = size * 2;
                docIds = java.util.Arrays.copyOf(docIds, newCapacity);
                termFreqs = java.util.Arrays.copyOf(termFreqs, newCapacity);
            }
            docIds[size] = docId;
            termFreqs[size] = termFreq;
            size++;
        }
    }

    /**
     * 读路径的线程本地暂存。
     *
     * <p>用 {@code stamps[doc] == currentStamp} 判断「本轮是否已经给这篇文档
     * 打过分」，而不是每次查询 new 一个 HashMap 再 Integer/Double 装箱。
     * stamp 递增到 int 上限时才整表清零一次。
     */
    private static final class Bm25Scratch {
        double[] scores = new double[0];
        int[] stamps = new int[0];
        int[] touched = new int[0];
        int touchedCount;
        int stamp;

        int[] topIds = new int[0];
        float[] topScores = new float[0];
        int[] resultIds = new int[0];
        float[] resultScores = new float[0];

        void ensureDocCapacity(int required) {
            if (scores.length >= required) {
                return;
            }
            int capacity = Math.max(required, Math.max(64, scores.length * 2));
            scores = new double[capacity];
            stamps = new int[capacity];
            touched = new int[capacity];
        }

        void ensureTopCapacity(int required) {
            if (topIds.length >= required) {
                return;
            }
            int capacity = Math.max(required, Math.max(8, topIds.length * 2));
            topIds = new int[capacity];
            topScores = new float[capacity];
        }

        void ensureResultCapacity(int required) {
            if (resultIds.length >= required) {
                return;
            }
            int capacity = Math.max(required, Math.max(8, resultIds.length * 2));
            resultIds = new int[capacity];
            resultScores = new float[capacity];
        }

        int nextStamp() {
            if (stamp == Integer.MAX_VALUE) {
                java.util.Arrays.fill(stamps, 0);
                stamp = 0;
            }
            return ++stamp;
        }
    }

    /** 小顶堆的比较：a 比 b 更差（分数低，或同分业务 id 更大）。 */
    private static boolean worseTop(float scoreA, int idA, float scoreB, int idB) {
        if (scoreA != scoreB) {
            return scoreA < scoreB;
        }
        return idA > idB;
    }

    /** 新元素是否优于堆顶（堆顶是最差）。 */
    private static boolean betterThanTop(float score, int id, float topScore, int topId) {
        if (score != topScore) {
            return score > topScore;
        }
        return id < topId;
    }

    private static void siftUpTop(int[] ids, float[] scores, int index) {
        while (index > 0) {
            int parent = (index - 1) >>> 1;
            if (!worseTop(scores[index], ids[index], scores[parent], ids[parent])) {
                break;
            }
            swapTop(ids, scores, index, parent);
            index = parent;
        }
    }

    private static void siftDownTop(int[] ids, float[] scores, int size) {
        int index = 0;
        int half = size >>> 1;
        while (index < half) {
            int left = (index << 1) + 1;
            int right = left + 1;
            int worst = left;
            if (right < size && worseTop(scores[right], ids[right], scores[left], ids[left])) {
                worst = right;
            }
            if (!worseTop(scores[worst], ids[worst], scores[index], ids[index])) {
                break;
            }
            swapTop(ids, scores, index, worst);
            index = worst;
        }
    }

    private static void popTopRoot(int[] ids, float[] scores, int size) {
        int last = size - 1;
        ids[0] = ids[last];
        scores[0] = scores[last];
        siftDownTop(ids, scores, last);
    }

    private static void swapTop(int[] ids, float[] scores, int i, int j) {
        int id = ids[i];
        ids[i] = ids[j];
        ids[j] = id;
        float score = scores[i];
        scores[i] = scores[j];
        scores[j] = score;
    }

    /**
     * 加入一篇文档。
     *
     * <p>同一个 id 重复加入 = <b>替换</b>：倒排表里删旧文档很贵，所以把旧版本
     * 标记成 superseded（逻辑删除），检索时跳过；文档统计量仍会多算一条旧版本，
     * 下次压实重建时会自然消失。追加两条同 id 的文档会让检索结果出现重复 id，
     * 进而污染 RRF 融合。
     */
    public void add(int id, String text) {
        List<String> tokens = Bm25Tokenizer.tokenize(text);
        if (tokens.isEmpty()) {
            return;
        }

        // 先统计本文档内的词频
        Map<String, Integer> termFreqs = new HashMap<>();
        for (String token : tokens) {
            termFreqs.merge(token, 1, Integer::sum);
        }

        lock.writeLock().lock();
        try {
            int internal = docCount;
            ensureCapacity(internal + 1);
            Integer previous = latestDoc.put(id, internal);
            if (previous != null) {
                superseded[previous] = true;
            }
            externalIds[internal] = id;
            docLengths[internal] = tokens.size();
            totalTokens += tokens.size();

            for (Map.Entry<String, Integer> entry : termFreqs.entrySet()) {
                postings.computeIfAbsent(entry.getKey(), t -> new PostingList())
                        .add(internal, entry.getValue());
            }
            docCount++;
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * 检索 top-k。
     *
     * <p>返回的分数是 BM25 原始分（无上界），与向量检索的余弦相似度
     * <b>不可比</b>。所以融合时必须用只看排名的 RRF，
     * 而不是把两种分数加权相加。
     */
    public List<SearchResult> search(String query, int k) {
        return search(query, k, null);
    }

    /**
     * 带原生过滤的 top-k：谓词在<b>打分阶段</b>就生效，不再先超量召回再筛。
     *
     * <p>对低选择性查询，先取 2000 条再筛既浪费打分又可能筛不够；
     * 直接把 {@code filter} 推到 posting 遍历里，只给合格文档累加分数。
     *
     * @param filter 按业务 id 判定的谓词；null 等价于不过滤
     */
    public List<SearchResult> search(String query, int k, IntPredicate filter) {
        if (k <= 0) {
            return List.of();
        }
        List<String> rawTokens = Bm25Tokenizer.tokenize(query);
        if (rawTokens.isEmpty()) {
            return List.of();
        }
        // 去重：重复的查询词不该让同一篇文档重复加分（原因见方法内注释）
        Set<String> terms = new LinkedHashSet<>(rawTokens);

        lock.readLock().lock();
        try {
            if (docCount == 0) {
                return List.of();
            }
            double averageLength = (double) totalTokens / docCount;

            // 线程本地累加器：scores/stamps 按内部 doc 号索引，用 stamp 代替
            // 「每次查询清零整个数组」。这样既不分配 HashMap，也不装箱 Integer/Double。
            Bm25Scratch scratch = this.scratch.get();
            scratch.ensureDocCapacity(docCount);
            scratch.ensureTopCapacity(k);
            int stamp = scratch.nextStamp();
            scratch.touchedCount = 0;

            double[] scores = scratch.scores;
            int[] stamps = scratch.stamps;
            int[] touched = scratch.touched;

            for (String term : terms) {
                PostingList list = postings.get(term);
                if (list == null) {
                    continue;
                }
                double idf = inverseDocumentFrequency(list.size);
                for (int i = 0; i < list.size; i++) {
                    int doc = list.docIds[i];
                    if (superseded[doc]) {
                        // 同 id 的旧版本：保留在倒排表里（删起来贵），但不参与打分
                        continue;
                    }
                    if (filter != null && !filter.test(externalIds[doc])) {
                        // 过滤下推：不合格文档连分数都不累加
                        continue;
                    }
                    if (stamps[doc] != stamp) {
                        stamps[doc] = stamp;
                        scores[doc] = 0.0;
                        touched[scratch.touchedCount++] = doc;
                    }
                    int tf = list.termFreqs[i];
                    double lengthRatio = docLengths[doc] / averageLength;
                    double denominator = tf + K1 * (1 - B + B * lengthRatio);
                    scores[doc] += idf * (tf * (K1 + 1)) / denominator;
                }
            }

            if (scratch.touchedCount == 0) {
                return List.of();
            }

            // top-k 用两个原始数组做小顶堆（根是最差）。比较顺序与
            // SearchResult.compareTo 完全一致：分数降序、同分业务 id 升序。
            int[] topIds = scratch.topIds;
            float[] topScores = scratch.topScores;
            int topCount = 0;

            for (int i = 0; i < scratch.touchedCount; i++) {
                int doc = touched[i];
                float score = (float) scores[doc];
                int id = externalIds[doc];
                if (topCount < k) {
                    topIds[topCount] = id;
                    topScores[topCount] = score;
                    siftUpTop(topIds, topScores, topCount);
                    topCount++;
                } else if (betterThanTop(score, id, topScores[0], topIds[0])) {
                    topIds[0] = id;
                    topScores[0] = score;
                    siftDownTop(topIds, topScores, topCount);
                }
            }

            int resultCount = topCount;
            scratch.ensureResultCapacity(resultCount);
            int[] resultIds = scratch.resultIds;
            float[] resultScores = scratch.resultScores;
            // 小顶堆弹出顺序是最差 -> 最好；反向填数组得到降序
            for (int i = resultCount - 1; i >= 0; i--) {
                resultIds[i] = topIds[0];
                resultScores[i] = topScores[0];
                popTopRoot(topIds, topScores, topCount);
                topCount--;
            }

            List<SearchResult> result = new ArrayList<>(resultCount);
            for (int i = 0; i < resultCount; i++) {
                result.add(new SearchResult(resultIds[i], resultScores[i]));
            }
            return result;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * IDF：{@code ln(1 + (N - df + 0.5) / (df + 0.5))}。
     *
     * <p>外面加 1 再取对数，保证它恒为正 —— 经典 BM25 在 df > N/2 时
     * IDF 会变负，导致"包含这个词反而扣分"，是个已知的怪现象。
     */
    private double inverseDocumentFrequency(int documentFrequency) {
        return Math.log(1.0 + (docCount - documentFrequency + 0.5)
                / (documentFrequency + 0.5));
    }

    public int size() {
        lock.readLock().lock();
        try {
            return docCount;
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 词表大小，用于观测分词效果（太大说明切得太碎）。 */
    public int termCount() {
        lock.readLock().lock();
        try {
            return postings.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 平均文档长度（token 数），BM25 的长度归一化基准。 */
    public double averageDocumentLength() {
        lock.readLock().lock();
        try {
            return docCount == 0 ? 0 : (double) totalTokens / docCount;
        } finally {
            lock.readLock().unlock();
        }
    }

    public void clear() {
        lock.writeLock().lock();
        try {
            postings.clear();
            externalIds = new int[INITIAL_DOC_CAPACITY];
            docLengths = new int[INITIAL_DOC_CAPACITY];
            superseded = new boolean[INITIAL_DOC_CAPACITY];
            latestDoc.clear();
            docCount = 0;
            totalTokens = 0;
        } finally {
            lock.writeLock().unlock();
        }
    }

    private void ensureCapacity(int required) {
        if (required <= externalIds.length) {
            return;
        }
        int newCapacity = Math.max(required, externalIds.length * 2);
        externalIds = java.util.Arrays.copyOf(externalIds, newCapacity);
        docLengths = java.util.Arrays.copyOf(docLengths, newCapacity);
        superseded = java.util.Arrays.copyOf(superseded, newCapacity);
    }
}
