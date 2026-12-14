package com.vectorsearch.core.hnsw;

import com.vectorsearch.core.DistanceMetrics;
import com.vectorsearch.core.DistanceMetricsSimd;
import com.vectorsearch.core.SearchResult;
import com.vectorsearch.core.VectorIndex;
import com.vectorsearch.core.quant.Quantization;
import com.vectorsearch.core.quant.ScalarQuantizer;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.IntPredicate;

/**
 * HNSW（Hierarchical Navigable Small World）近似最近邻索引 —— 从零实现。
 *
 * <h2>核心思想</h2>
 * 把向量组织成一张<b>分层</b>的邻近图：上层节点稀疏、边长跨得大，用于快速跳到目标区域；
 * 下层节点稠密，用于精确收敛。查询时从顶层贪心下降到第 0 层，每层只走"比当前更近"的邻居。
 *
 * <h2>与暴力检索的关系</h2>
 * 这是<b>近似</b>算法：用少量 recall 损失换数量级的延迟下降。
 * 因此必须用 {@link com.vectorsearch.core.bruteforce.BruteForceIndex} 的结果当
 * ground truth 来量化 recall —— 否则"很快"是没有意义的。
 *
 * <h2>存储布局：全部扁平化</h2>
 *
 * 最初每个节点用独立对象表示（{@code List<float[]>} + {@code List<int[][]>}）。
 * 10 万节点时这会产生约 <b>30 万个对象</b>：每个 {@code float[]}、每个 {@code int[][]}、
 * 每层一个 {@code int[]}，再加上 {@code List<Integer>} 的装箱。后果有两个：
 * 一是遍历邻居时不停追指针，缓存命中率差；二是垃圾回收要管理海量小对象。
 *
 * <p>现在整个索引只有 <b>7 个数组</b>：
 *
 * <pre>
 *   vectorStore    float[]  节点向量连续存放，第 i 条在 i*dimension 处
 *   externalIdStore int[]   业务 id
 *   levelStore     byte[]   层高（最大 32，一字节足够）
 *   layer0Links    int[]    第 0 层邻接表，步长固定为 mMax0
 *   layer0Count    short[]  第 0 层每个节点的邻居数
 *   upperStore     int[]    第 1 层以上，按 (节点, 层) 紧凑打包
 *   upperOffset    int[]    每个节点的上层槽位起点，-1 表示没有上层
 * </pre>
 *
 * <p>访问标记<b>不在其中</b>：它是线程本地的，每个线程各持一份 int[capacity]。
 * 原因是读路径不能写共享状态 —— 见 {@link #visitedScratch}。
 *
 * <p><b>关键的兼容性问题</b>：扁平存储要求距离计算支持"数组 + 偏移量"而不是
 * 两个独立数组，否则每算一次距离都得先把向量复制出来，扁平化就白做了。
 * 这正是 {@link DistanceMetricsSimd#dot(float[], int, float[], int, int)} 存在的理由 ——
 * 数据连续之后，SIMD 从整块大数组按偏移加载，比原来追引用跳转更友好。
 *
 * <h2>为什么不做堆外内存</h2>
 * Java 21 的 {@code java.lang.foreign} 仍是<b>预览特性</b>，用它会要求
 * {@code --enable-preview} 并把项目锁死在特定 JDK 版本上。
 * 而绕过它的方案（直接 {@code ByteBuffer}）无法配合 Vector API 的
 * {@code fromArray}，只能退化回标量距离 —— 那会丢掉 5.3 倍的 SIMD 收益，
 * 得不偿失。所以当前选择是「扁平 + SIMD」，堆外留待 JDK 22+ 之后再做。
 * 这个取舍本身比硬塞一个半成品堆外实现更值得说。
 *
 * <h2>并发模型</h2>
 * 读（{@link #search}）加读锁，可并发；写（{@link #add}）加写锁，独占。
 */
public class HnswIndex implements VectorIndex {

    /** 初始容量，之后按需翻倍。 */
    private static final int INITIAL_CAPACITY = 1024;

    /** 上层邻接表的初始容量（int 个数）。 */
    private static final int INITIAL_UPPER_STORE = 4096;

    private final int dimension;
    private final HnswParams params;
    private final Random random;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    // ---------- 扁平存储 ----------
    /**
     * f32 模式下的向量存储。SQ8 模式下为 {@code null}。
     *
     * <p>两个存储互斥：任一时刻只有一个非 null，所有访问点都必须先看
     * {@link #quantization}，不能直接假设 {@code vectorStore} 一定可用。
     */
    private float[] vectorStore;

    /** SQ8 模式下的 int8 向量存储，第 i 条向量占 {@code dimension} 个字节。 */
    private byte[] quantizedStore;

    /**
     * SQ8 的量化刻度（{@code q = clamp(round(x * quantScale))}）。
     *
     * <p>它必须跟着索引走并写进快照 —— 刻度不同就等于两套编码，
     * 用错的刻度解码出来的向量「看起来正常」，结果却全错，这类 bug 极难排查。
     */
    private float quantScale;

    /** {@code 1 / quantScale}：融合内核只在最后乘一次，循环里不做除法。 */
    private float invQuantScale;

    /** 向量存储精度。{@link Quantization#NONE} 时全部走 f32 路径，行为与量化前完全一致。 */
    private final Quantization quantization;

    /**
     * 建图时当前节点的 float 形态。
     *
     * <p>SQ8 下存储里已经是 int8 了，但插入时用来做「查询点」的仍是这条向量的
     * 原始精度版本 —— 否则量化误差会在建图阶段被放大成结构错误。
     */
    private float[] buildBuffer;

    private int[] externalIdStore;
    private byte[] levelStore;
    private int[] layer0Links;
    private short[] layer0Count;
    private int[] upperStore;
    private int[] upperOffset;
    private int upperStoreSize;

    /**
     * 业务 id → 内部节点号。重复写入同一 id 时用来原地替换，而不是追加一条新节点。
     * 追加会让检索结果里出现同一个 id 的两条记录，RRF 融合时还会被当成两个候选。
     */
    private final java.util.Map<Integer, Integer> idToNode = new java.util.HashMap<>();

    /**
     * 这几个计数会被 {@link #size()} / {@link #capacity()} / {@link #maxLevel()}
     * 无锁读取，必须 volatile 保证可见性。写路径仍在写锁内。
     */
    private volatile int capacity;
    private volatile int nodeCount;

    // ---------- 图入口 ----------
    private volatile int entryPoint = -1;
    private volatile int maxLevel = -1;

    /**
     * 每个线程自己的访问标记 —— <b>读路径上唯一的可写状态</b>。
     *
     * <p>最初 {@code visitedStamp} 是索引里的一个共享 {@code int[]}，
     * 所有线程共用一个数组和一个令牌。单线程下这没问题，多线程下却是灾难：
     * 每做一次搜索，每个线程都要往同一片内存写标记，缓存行在核心之间
     * 来回失效（<b>伪共享</b>），线程越多争得越凶。
     *
     * <p>改成线程本地之后，读路径不再写任何共享状态。这不只是省掉争用 ——
     * 它还是「读操作可以无锁并发」这个结论的<b>前提</b>：只要读路径不写共享状态，
     * 理论上就不需要读锁。
     *
     * <p>代价是每个线程各持有一份 {@code int[capacity]}。2 万节点约 80 KB/线程，
     * 几百个线程才会到几十 MB —— 对检索服务来说是划算的交换。
     */
    private final ThreadLocal<VisitedScratch> visitedScratch =
            ThreadLocal.withInitial(VisitedScratch::new);

    /**
     * 可复用的原始类型二叉堆：{@code int[]} + {@code float[]}，不装箱、不建对象。
     *
     * <p>HNSW 的每层搜索要维护三个堆（待扩展候选、前沿、过滤结果）。
     * 用 {@code PriorityQueue<SearchResult>} 时每次 push 都会建一个 record，
     * 一个 20 万点、ef=100 的查询会产生几万个短命对象，GC 压力直接进 P99。
     *
     * <p>堆序：max 模式根是「最好」（分数高优先，同分 id 小优先）；
     * min 模式根是「最差」（分数低优先，同分 id 大优先）。这与
     * {@link SearchResult#compareTo} 的排序完全一致，保证最终 top-k 稳定。
     */
    static final class IntFloatHeap {
        private int[] ids;
        private float[] scores;
        private int size;
        private final boolean maxHeap;

        IntFloatHeap(boolean maxHeap, int initialCapacity) {
            this.maxHeap = maxHeap;
            int capacity = Math.max(4, initialCapacity);
            this.ids = new int[capacity];
            this.scores = new float[capacity];
        }

        int size() {
            return size;
        }

        boolean isEmpty() {
            return size == 0;
        }

        boolean isMaxHeap() {
            return maxHeap;
        }

        int peekId() {
            return ids[0];
        }

        float peekScore() {
            return scores[0];
        }

        void clear() {
            size = 0;
        }

        void push(int id, float score) {
            if (size == ids.length) {
                grow();
            }
            int i = size++;
            ids[i] = id;
            scores[i] = score;
            siftUp(i);
        }

        /** 弹出根节点（max 堆是最好，min 堆是最差），返回 id。 */
        int popId() {
            int top = ids[0];
            removeRoot();
            return top;
        }

        /** 弹出根节点并返回分数。 */
        float popScore() {
            float top = scores[0];
            removeRoot();
            return top;
        }

        /** 弹出根节点，把 id/分数写进调用方的输出数组。 */
        void popInto(int[] outIds, float[] outScores, int index) {
            outIds[index] = ids[0];
            outScores[index] = scores[0];
            removeRoot();
        }

        /** 替换根节点（调用方保证新元素比根更"好"），并重新下滤。 */
        void replaceTop(int id, float score) {
            ids[0] = id;
            scores[0] = score;
            siftDown(0);
        }

        /**
         * 新元素是否优于当前根（分数更高，或同分 id 更小）。
         * 用于「堆已满，判定要不要替换」。空堆返回 true。
         */
        boolean betterThanTop(int id, float score) {
            if (size == 0) {
                return true;
            }
            if (score != scores[0]) {
                return score > scores[0];
            }
            return id < ids[0];
        }

        private boolean better(float scoreA, int idA, float scoreB, int idB) {
            if (scoreA != scoreB) {
                return maxHeap ? scoreA > scoreB : scoreA < scoreB;
            }
            return maxHeap ? idA < idB : idA > idB;
        }

        private void siftUp(int index) {
            while (index > 0) {
                int parent = (index - 1) >>> 1;
                if (!better(scores[index], ids[index], scores[parent], ids[parent])) {
                    break;
                }
                swap(index, parent);
                index = parent;
            }
        }

        private void siftDown(int index) {
            int half = size >>> 1;
            while (index < half) {
                int left = (index << 1) + 1;
                int right = left + 1;
                int best = left;
                if (right < size
                        && better(scores[right], ids[right], scores[left], ids[left])) {
                    best = right;
                }
                if (!better(scores[best], ids[best], scores[index], ids[index])) {
                    break;
                }
                swap(index, best);
                index = best;
            }
        }

        private void removeRoot() {
            if (size == 0) {
                throw new IllegalStateException("堆为空");
            }
            int last = --size;
            if (last > 0) {
                ids[0] = ids[last];
                scores[0] = scores[last];
                siftDown(0);
            }
        }

        private void swap(int i, int j) {
            int id = ids[i];
            ids[i] = ids[j];
            ids[j] = id;
            float score = scores[i];
            scores[i] = scores[j];
            scores[j] = score;
        }

        private void grow() {
            int newCapacity = ids.length * 2;
            ids = Arrays.copyOf(ids, newCapacity);
            scores = Arrays.copyOf(scores, newCapacity);
        }
    }

    /** 线程本地的搜索暂存区。容量按索引容量对齐，索引扩容后由搜索路径重建。 */
    private static final class VisitedScratch {
        int[] visited = new int[0];
        int token;
        /** 待扩展候选：max 堆，根是当前最近的点。 */
        final IntFloatHeap candidates = new IntFloatHeap(true, 64);
        /** 前沿：min 堆，根是已评估节点里最差的（用于停止判据）。 */
        final IntFloatHeap frontier = new IntFloatHeap(false, 64);
        /** 过滤模式下的匹配结果：min 堆，根是最差的匹配。 */
        final IntFloatHeap filteredResult = new IntFloatHeap(false, 64);
        /** 低选择性过滤时的精确线性扫描 top-k：min 堆。 */
        final IntFloatHeap exactTop = new IntFloatHeap(false, 64);
        /** 层结果降序输出缓冲；跨查询复用，不参与结果对象分配。 */
        int[] outputIds = new int[0];
        float[] outputScores = new float[0];

        void ensureOutput(int required) {
            if (outputIds.length >= required) {
                return;
            }
            int capacity = Math.max(required, Math.max(64, outputIds.length * 2));
            outputIds = new int[capacity];
            outputScores = new float[capacity];
        }
    }

    public HnswIndex(int dimension, HnswParams params) {
        this(dimension, params, 42L);
    }

    /**
     * @param seed 固定随机种子，让每次构建出的图完全一致 ——
     *             压测报告要可复现，随机图会让两次跑的 recall 对不上
     */
    public HnswIndex(int dimension, HnswParams params, long seed) {
        this(dimension, params, seed, Quantization.NONE);
    }

    /**
     * @param quantization 向量存储精度。{@link Quantization#SQ8} 用 1/4 的内存换量化噪声，
     *                     代价与收益见 {@link ScalarQuantizer} 的类注释
     */
    public HnswIndex(int dimension, HnswParams params, long seed, Quantization quantization) {
        this(dimension, params, seed, quantization, INITIAL_CAPACITY);
    }

    /**
     * 指定初始容量的私有构造器。
     *
     * <p>从快照恢复时用得到：不知道节点数就先分配 {@link #INITIAL_CAPACITY}、
     * 再按实际节点数重新分配，等于把向量存储分配两次（10 万点 × 512 维是 200 MB）。
     * 恢复路径先读出 header 里的 nodeCount，再按它一次分配到位。
     */
    private HnswIndex(int dimension, HnswParams params, long seed,
                      Quantization quantization, int initialCapacity) {
        if (dimension <= 0) {
            throw new IllegalArgumentException("dimension 必须为正数: " + dimension);
        }
        if (params.mMax0() > Short.MAX_VALUE) {
            throw new IllegalArgumentException(
                    "m 过大，第 0 层邻居数 " + params.mMax0() + " 超出 short 表示范围");
        }
        this.dimension = dimension;
        this.params = params;
        this.quantization = quantization == null ? Quantization.NONE : quantization;
        this.quantScale = ScalarQuantizer.recommendedScale(dimension);
        this.invQuantScale = 1f / quantScale;
        this.random = new Random(seed);
        this.capacity = Math.max(initialCapacity, 1);
        allocate(this.capacity);
    }

    // =====================================================================
    // 容量管理
    // =====================================================================

    private void allocate(int newCapacity) {
        this.capacity = newCapacity;
        if (quantization == Quantization.SQ8) {
            // 互斥：SQ8 时不分配 float 存储，否则内存翻倍就白省了
            this.vectorStore = null;
            this.quantizedStore = new byte[newCapacity * dimension];
        } else {
            this.vectorStore = new float[newCapacity * dimension];
            this.quantizedStore = null;
        }
        this.buildBuffer = new float[dimension];
        this.externalIdStore = new int[newCapacity];
        this.levelStore = new byte[newCapacity];
        this.layer0Links = new int[newCapacity * params.mMax0()];
        this.layer0Count = new short[newCapacity];
        this.upperOffset = new int[newCapacity];
        Arrays.fill(this.upperOffset, -1);
        this.upperStore = new int[INITIAL_UPPER_STORE];
        this.upperStoreSize = 0;
    }

    private void ensureCapacity(int required) {
        if (required <= capacity) {
            return;
        }
        int newCapacity = Math.max(required, capacity * 2);

        // 步长固定，整块拷贝即可
        if (quantization == Quantization.SQ8) {
            byte[] grown = new byte[newCapacity * dimension];
            System.arraycopy(quantizedStore, 0, grown, 0, nodeCount * dimension);
            quantizedStore = grown;
        } else {
            float[] newVectors = new float[newCapacity * dimension];
            System.arraycopy(vectorStore, 0, newVectors, 0, nodeCount * dimension);
            vectorStore = newVectors;
        }

        int[] newLayer0 = new int[newCapacity * params.mMax0()];
        System.arraycopy(layer0Links, 0, newLayer0, 0, nodeCount * params.mMax0());
        layer0Links = newLayer0;

        externalIdStore = Arrays.copyOf(externalIdStore, newCapacity);
        levelStore = Arrays.copyOf(levelStore, newCapacity);
        layer0Count = Arrays.copyOf(layer0Count, newCapacity);
        // visitedStamp 已改为线程本地，容器扩容时不必跟着拷贝；
        // 各线程在下次搜索时按 capacity 自行重建。

        int[] newUpperOffset = Arrays.copyOf(upperOffset, newCapacity);
        Arrays.fill(newUpperOffset, capacity, newCapacity, -1);
        upperOffset = newUpperOffset;

        capacity = newCapacity;
    }

    private void ensureUpperStore(int required) {
        if (required <= upperStore.length) {
            return;
        }
        upperStore = Arrays.copyOf(upperStore, Math.max(required, upperStore.length * 2));
    }

    // =====================================================================
    // 邻接表读写（把两种布局的差异收敛在这四个方法里）
    // =====================================================================

    private int neighborCount(int node, int layer) {
        if (layer == 0) {
            return layer0Count[node];
        }
        int offset = upperOffset[node];
        if (offset < 0) {
            return 0;
        }
        return upperStore[offset + (layer - 1) * (params.m() + 1)];
    }

    private int neighborAt(int node, int layer, int index) {
        if (layer == 0) {
            return layer0Links[node * params.mMax0() + index];
        }
        return upperStore[upperOffset[node] + (layer - 1) * (params.m() + 1) + 1 + index];
    }

    private void appendNeighbor(int node, int layer, int count, int target) {
        if (layer == 0) {
            layer0Links[node * params.mMax0() + count] = target;
            layer0Count[node] = (short) (count + 1);
        } else {
            int slot = upperOffset[node] + (layer - 1) * (params.m() + 1);
            upperStore[slot] = count + 1;
            upperStore[slot + 1 + count] = target;
        }
    }

    private void setNeighbors(int node, int layer, int[] neighbors) {
        if (layer == 0) {
            System.arraycopy(neighbors, 0, layer0Links, node * params.mMax0(), neighbors.length);
            layer0Count[node] = (short) neighbors.length;
            return;
        }
        int slot = upperOffset[node] + (layer - 1) * (params.m() + 1);
        upperStore[slot] = neighbors.length;
        System.arraycopy(neighbors, 0, upperStore, slot + 1, neighbors.length);
    }

    // =====================================================================
    // 距离
    // =====================================================================

    /** query 是一段独立缓冲（从偏移量 queryOffset 开始），与扁平存储中的节点比。 */
    private float similarity(float[] query, int queryOffset, int nodeId) {
        // 用 SIMD：距离计算是建图与查询的绝对热点。
        // 512 维下实测 61.3ns vs 标量 326.6ns（见 bench/REPORT.md）。
        if (quantization == Quantization.SQ8) {
            // 融合内核：直接在 byte 存储上做 B2F + fma，不再解码到临时 float[]，
            // 也不在循环里做除法（invQuantScale 只在最后乘一次）。
            return DistanceMetricsSimd.dotFloatByte(
                    query, queryOffset, quantizedStore, nodeId * dimension,
                    dimension, invQuantScale);
        }
        return DistanceMetricsSimd.dot(
                query, queryOffset, vectorStore, nodeId * dimension, dimension);
    }

    /** 两个节点之间比。 */
    private float similarityNodes(int nodeA, int nodeB) {
        if (quantization == Quantization.SQ8) {
            // int8 × int8 直接算：127×127×512 = 8.26M，float 整数累加无溢出。
            return DistanceMetricsSimd.dotByteByte(
                    quantizedStore, nodeA * dimension,
                    quantizedStore, nodeB * dimension,
                    dimension, invQuantScale * invQuantScale);
        }
        return DistanceMetricsSimd.dot(
                vectorStore, nodeA * dimension, vectorStore, nodeB * dimension, dimension);
    }

    /**
     * 把一条<b>已归一化</b>的向量写进存储。
     *
     * <p>f32 原样拷贝；SQ8 量化后写入 —— 量化发生在<b>入库时</b>，
     * 之后所有距离计算用的都是量化后的值，存与算看到的是同一份数据。
     * 如果入库存 float、检索时才现量化，内存一点没省，只是白加一层误差。
     */
    private void storeVector(int nodeId, float[] normalized) {
        int base = nodeId * dimension;
        if (quantization == Quantization.SQ8) {
            ScalarQuantizer.encode(normalized, 0, quantizedStore, base, dimension, quantScale);
        } else {
            System.arraycopy(normalized, 0, vectorStore, base, dimension);
        }
    }

    /** 把第 {@code nodeId} 条向量读成 float（SQ8 下是解码，f32 下是拷贝）。 */
    private void readVector(int nodeId, float[] out) {
        int base = nodeId * dimension;
        if (quantization == Quantization.SQ8) {
            ScalarQuantizer.decode(quantizedStore, base, out, 0, dimension, quantScale);
        } else {
            System.arraycopy(vectorStore, base, out, 0, dimension);
        }
    }

    // =====================================================================
    // 写入
    // =====================================================================

    @Override
    public void add(int id, float[] vector) {
        validate(vector);
        lock.writeLock().lock();
        try {
            insertLocked(id, vector);
        } finally {
            lock.writeLock().unlock();
        }
    }

    private void insertLocked(int externalId, float[] vector) {
        // 重复 id = 重新索引：原地更新向量，不新增节点。
        // 图的边暂时保持原样（改向量后局部结构可能不再最优），但至少
        // 不会出现「同一个 id 两条命中」这种会污染 RRF 和最终结果的重复项。
        Integer existing = idToNode.get(externalId);
        if (existing != null) {
            System.arraycopy(vector, 0, buildBuffer, 0, dimension);
            DistanceMetrics.normalizeInPlace(buildBuffer, 0, dimension);
            storeVector(existing, buildBuffer);
            return;
        }

        ensureCapacity(nodeCount + 1);

        int nodeId = nodeCount;
        int level = randomLevel();
        // 归一到构建缓冲，再按存储精度写进去 —— 不产生任何临时数组。
        // 建图阶段的「查询点」也用它：SQ8 下存储里已经是 int8，
        // 若拿解码值去建图，量化误差会在邻居选择时被放大成结构错误。
        System.arraycopy(vector, 0, buildBuffer, 0, dimension);
        DistanceMetrics.normalizeInPlace(buildBuffer, 0, dimension);
        storeVector(nodeId, buildBuffer);

        externalIdStore[nodeId] = externalId;
        levelStore[nodeId] = (byte) level;
        layer0Count[nodeId] = 0;
        upperOffset[nodeId] = -1;

        // 上层槽位一次性预留：每个 (节点, 层) 占 m+1 个 int（第 0 个存邻居数）
        if (level >= 1) {
            int slotSize = level * (params.m() + 1);
            ensureUpperStore(upperStoreSize + slotSize);
            Arrays.fill(upperStore, upperStoreSize, upperStoreSize + slotSize, 0);
            upperOffset[nodeId] = upperStoreSize;
            upperStoreSize += slotSize;
        }

        nodeCount++;
        idToNode.put(externalId, nodeId);

        // 第一个节点：直接成为入口，没有图可走
        if (entryPoint == -1) {
            entryPoint = nodeId;
            maxLevel = level;
            return;
        }

        // 查询就是刚写进构建缓冲的这个节点本身；f32 与 SQ8 走同一条路径，
        // 都是「一份 float 数组 + 偏移量 0」
        float[] query = buildBuffer;
        int queryOffset = 0;

        int current = entryPoint;
        float currentSim = similarity(query, queryOffset, current);

        // ---- 阶段 1：从顶层贪心下降到 level+1 层 ----
        for (int l = maxLevel; l > level; l--) {
            current = greedyDescend(query, queryOffset, current, currentSim, l);
            currentSim = similarity(query, queryOffset, current);
        }

        // ---- 阶段 2：从 min(level, maxLevel) 层逐层下降，边搜边连 ----
        VisitedScratch scratch = scratchForCapacity();
        for (int l = Math.min(level, maxLevel); l >= 0; l--) {
            IntFloatHeap found = searchLayer(
                    query, queryOffset, current, params.efConstruction(), l,
                    null, params.efConstruction(), scratch);
            int foundCount = found.size();
            scratch.ensureOutput(foundCount);
            drainDescending(found, scratch.outputIds, scratch.outputScores);

            int maxLinks = params.maxLinks(l);
            int[] neighbors = selectNeighborsHeuristic(
                    scratch.outputIds, scratch.outputScores, foundCount, maxLinks);
            setNeighbors(nodeId, l, neighbors);

            // 建立反向边。反向边可能因超出上限被剪枝，这是 HNSW 的正常行为
            for (int neighbor : neighbors) {
                addLink(neighbor, l, nodeId);
            }

            if (foundCount > 0) {
                current = scratch.outputIds[0];
                currentSim = scratch.outputScores[0];
            }
        }

        if (level > maxLevel) {
            maxLevel = level;
            entryPoint = nodeId;
        }
    }

    /** 在指定层贪心走到局部最优。用于上层快速逼近。 */
    private int greedyDescend(float[] query, int queryOffset, int start, float startSim, int layer) {
        int current = start;
        float currentSim = startSim;
        boolean improved = true;
        while (improved) {
            improved = false;
            int count = neighborCount(current, layer);
            for (int i = 0; i < count; i++) {
                int neighbor = neighborAt(current, layer, i);
                float sim = similarity(query, queryOffset, neighbor);
                if (sim > currentSim) {
                    currentSim = sim;
                    current = neighbor;
                    improved = true;
                }
            }
        }
        return current;
    }

    /**
     * 加一条边；超出上限时用启发式剪枝。
     *
     * <p>剪枝不是"删掉最远的那个"那么简单 —— 要在「当前邻居 ∪ 新邻居」上重跑
     * 启发式，保持方向多样性。这是 HNSW 质量的关键细节，也是常见实现错误。
     */
    private void addLink(int node, int layer, int target) {
        int count = neighborCount(node, layer);
        for (int i = 0; i < count; i++) {
            if (neighborAt(node, layer, i) == target) {
                return; // 边已存在
            }
        }

        int maxLinks = params.maxLinks(layer);
        if (count < maxLinks) {
            appendNeighbor(node, layer, count, target);
            return;
        }

        int[] candidateIds = new int[count + 1];
        float[] candidateScores = new float[count + 1];
        for (int i = 0; i < count; i++) {
            int existing = neighborAt(node, layer, i);
            candidateIds[i] = existing;
            candidateScores[i] = similarityNodes(node, existing);
        }
        candidateIds[count] = target;
        candidateScores[count] = similarityNodes(node, target);

        // 剪枝的"查询点"就是这个节点自己（启发式只用到候选之间的相似度）
        int[] pruned = selectNeighborsHeuristic(
                candidateIds, candidateScores, count + 1, maxLinks);
        setNeighbors(node, layer, pruned);
    }

    // =====================================================================
    // 查询
    // =====================================================================

    @Override
    public List<SearchResult> search(float[] query, int k, int efSearch) {
        return search(query, k, efSearch, null);
    }

    @Override
    public List<SearchResult> search(float[] query, int k, int efSearch, IntPredicate filter) {
        validate(query);
        if (k <= 0) {
            return List.of();
        }

        lock.readLock().lock();
        try {
            if (entryPoint == -1) {
                return List.of();
            }

            // 归一化到临时缓冲，不改动调用方的数组。
            // 这是一次 2KB 的分配，相对微秒级的检索开销可以忽略
            float[] normalized = DistanceMetrics.normalizedCopy(query);

            int current = entryPoint;
            float currentSim = similarity(normalized, 0, current);

            // 上层：ef=1 的贪心下降，只找方向。
            // 注意这里**不应用过滤**：上层只负责把落点带到目标区域，
            // 不产出结果。如果上层也按 filter 跳过节点，很可能在稀疏的上层
            // 直接断掉，落点反而更差 —— 这也是过滤器必须下沉到第 0 层的原因。
            for (int l = maxLevel; l > 0; l--) {
                current = greedyDescend(normalized, 0, current, currentSim, l);
                currentSim = similarity(normalized, 0, current);
            }

            // 第 0 层：用 efSearch 的候选池做真正的收敛。
            // 把 topK 也传下去：带过滤时「凑够 k 条匹配」才是终止条件之一，
            // 只看 ef 会让高选择性下的遍历提前停住。
            int ef = Math.max(efSearch, k);
            VisitedScratch scratch = scratchForCapacity();
            IntFloatHeap found = searchLayer(
                    normalized, 0, current, ef, 0, filter, k, scratch);

            int foundCount = found.size();
            int take = Math.min(k, foundCount);
            scratch.ensureOutput(foundCount);
            drainDescending(found, scratch.outputIds, scratch.outputScores);

            // 整个遍历没有建过 SearchResult；只有最终要返回的 take 条才分配对象
            List<SearchResult> result = new ArrayList<>(take);
            for (int i = 0; i < take; i++) {
                result.add(new SearchResult(
                        externalIdStore[scratch.outputIds[i]],
                        scratch.outputScores[i]));
            }
            return result;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 在指定层搜索，返回按相似度<b>降序</b>（最近在前）排列的候选。
     *
     * <p>这是 HNSW 论文的 SEARCH-LAYER，两个堆的分工是关键：
     * <ul>
     *   <li>{@code candidates} —— 大顶堆（按相似度），每次弹出<b>最近</b>的待扩展节点</li>
     *   <li>{@code result} —— 小顶堆（按相似度），堆顶是<b>已保留结果里最差</b>的，
     *       用于 O(1) 判断新候选值不值得收、以及淘汰谁</li>
     * </ul>
     *
     * <p>终止条件：弹出来的候选比"已保留结果里最差的"还差，说明前沿已经没有希望。
     *
     * @param entry 起始节点（必须是第 layer 层存在的节点）
     */
    private IntFloatHeap searchLayer(float[] query, int queryOffset,
                                     int entry, int ef, int layer,
                                     IntPredicate filter, int desiredMatches,
                                     VisitedScratch scratch) {
        int token = nextVisitToken(scratch);
        int[] visited = scratch.visited;

        IntFloatHeap candidates = scratch.candidates;
        IntFloatHeap frontier = scratch.frontier;
        candidates.clear();
        frontier.clear();

        // 停止判据用的「前沿堆」：保存已评估节点里最好的 ef 个，堆顶是其中<b>最差</b>的。
        //
        // 不过滤时它和 result 是同一个东西（行为与原来完全一致）；
        // 一旦加了过滤就必须分开：result 只收匹配节点，在高选择性下会非常稀疏，
        // 拿它当停止线会让遍历在找到几条匹配之后就集体停下 —— 实测 1% 选择性下
        // 把 efSearch 从 50 加到 1000，recall 一直卡在 0.713 不动，就是这个原因。
        // 停止线必须衡量「我探索到多远」，而不是「我收集到几条」。
        boolean filtering = filter != null;
        IntFloatHeap result = filtering ? scratch.filteredResult : frontier;
        if (filtering) {
            result.clear();
        }

        float startScore = similarity(query, queryOffset, entry);
        visited[entry] = token;
        // 入口点永远参与扩展（哪怕它不匹配），否则高选择性过滤下可能一步都走不出去
        candidates.push(entry, startScore);
        frontier.push(entry, startScore);
        if (filtering && accepts(filter, entry)) {
            result.push(entry, startScore);
        }

        // 带过滤时的扩展预算：每个节点最多被访问一次，理论上自然会终止，
        // 但「匹配节点即使不进前沿堆也继续扩展」会多走一些节点 ——
        // 用预算兜底，避免极端过滤器下退化成对全图做一次无界遍历。
        int target = Math.max(1, desiredMatches);
        int budget = filtering ? Math.max(ef, target) * 32 : Integer.MAX_VALUE;
        int expansions = 0;

        while (!candidates.isEmpty() && expansions < budget) {
            float nearestScore = candidates.peekScore();
            int nearestId = candidates.popId();

            if (!filtering) {
                if (nearestScore < frontier.peekScore()) {
                    break;
                }
            } else if (result.size() >= target && nearestScore < result.peekScore()) {
                // 已经凑够目标条数，且剩余候选比已保留的最差匹配还差：
                // 再走下去不可能改善结果集。这是「凑够即停」，不是「遇到不匹配就停」。
                break;
            }

            expansions++;
            int count = neighborCount(nearestId, layer);
            for (int i = 0; i < count; i++) {
                int neighbor = neighborAt(nearestId, layer, i);
                if (visited[neighbor] == token) {
                    continue;
                }
                visited[neighbor] = token;

                float sim = similarity(query, queryOffset, neighbor);
                boolean promising = frontier.size() < ef || sim > frontier.peekScore();

                if (promising) {
                    candidates.push(neighbor, sim);
                    frontier.push(neighbor, sim);
                    if (frontier.size() > ef) {
                        frontier.popId();
                    }
                }

                // 关键修复：匹配判断必须在 promising 之外。
                // 原实现把「收进 result」放在 promising 分支里，当 frontier 被
                // 一堆不匹配的高分节点占满后，后面的匹配节点即使分数足够也不会被收进来，
                // 高选择性过滤下会少返回甚至返回空。
                if (filtering && accepts(filter, neighbor)) {
                    result.push(neighbor, sim);
                    if (result.size() > ef) {
                        result.popId();
                    }
                    // 匹配节点即使没进前沿堆也要继续扩展它的邻居：
                    // 它可能连着另一片匹配区域，而那片区域在非匹配的前沿里到不了。
                    if (!promising && result.size() < target) {
                        candidates.push(neighbor, sim);
                    }
                }
            }
        }

        // 不在遍历中建 SearchResult：由调用方一次性 drain 到复用数组，
        // 只在最终返回 top-k 时分配对象。
        return result;
    }

    /** 按索引容量准备线程本地 scratch（访问标记 + 三个可复用堆）。 */
    private VisitedScratch scratchForCapacity() {
        VisitedScratch scratch = visitedScratch.get();
        if (scratch.visited.length < capacity) {
            scratch.visited = new int[capacity];
            scratch.token = 0;
        }
        return scratch;
    }

    /**
     * 把堆里的元素按「分数降序、同分 id 升序」写进调用方数组。
     *
     * <p>max 堆依次弹出最好→最差；min 堆依次弹出最差→最好，所以反向填。
     * 全过程只操作原始数组，不产生 SearchResult。
     */
    private static void drainDescending(IntFloatHeap heap, int[] outIds, float[] outScores) {
        int n = heap.size();
        if (heap.isMaxHeap()) {
            for (int i = 0; i < n; i++) {
                heap.popInto(outIds, outScores, i);
            }
        } else {
            for (int i = n - 1; i >= 0; i--) {
                heap.popInto(outIds, outScores, i);
            }
        }
    }

    /** 过滤判定。内部节点号要先换成业务 id —— 过滤条件是用户按业务字段写的。 */
    private boolean accepts(IntPredicate filter, int node) {
        return filter == null || filter.test(externalIdStore[node]);
    }

    /**
     * 低选择性过滤时的精确线性扫描：顺序扫全部节点，只对通过 filter 的向量算距离。
     *
     * <p>为什么需要它：图遍历在 1% 选择性下即使把 ef 放大到 4096 也只能看到
     * 候选池的一小部分，recall 上限被图结构卡死；而当合格文档只有几百条时，
     * 直接全表 SIMD 线性扫描的总计算量反而更小，而且 <b>recall 是 100%</b>。
     *
     * <p>与 HNSW 搜索共享同一套 ThreadLocal scratch 和原始类型堆，
     * 遍历过程不分配 SearchResult。
     */
    public List<SearchResult> exactFilteredSearch(float[] query, int k, IntPredicate filter) {
        validate(query);
        if (k <= 0) {
            return List.of();
        }
        lock.readLock().lock();
        try {
            if (nodeCount == 0) {
                return List.of();
            }
            float[] normalized = DistanceMetrics.normalizedCopy(query);
            VisitedScratch scratch = scratchForCapacity();
            IntFloatHeap top = scratch.exactTop;
            top.clear();

            for (int node = 0; node < nodeCount; node++) {
                int externalId = externalIdStore[node];
                if (filter != null && !filter.test(externalId)) {
                    continue;
                }
                float score = quantization == Quantization.SQ8
                        ? DistanceMetricsSimd.dotFloatByte(
                                normalized, 0, quantizedStore, node * dimension,
                                dimension, invQuantScale)
                        : DistanceMetricsSimd.dot(
                                normalized, 0, vectorStore, node * dimension, dimension);
                top.push(externalId, score);
                if (top.size() > k) {
                    top.popId();
                }
            }

            int take = top.size();
            scratch.ensureOutput(take);
            drainDescending(top, scratch.outputIds, scratch.outputScores);
            List<SearchResult> result = new ArrayList<>(take);
            for (int i = 0; i < take; i++) {
                result.add(new SearchResult(
                        scratch.outputIds[i], scratch.outputScores[i]));
            }
            return result;
        } finally {
            lock.readLock().unlock();
        }
    }

    // =====================================================================
    // 邻居选择启发式（论文 Algorithm 4）
    // =====================================================================

    /**
     * 从候选集中挑出最多 {@code m} 个邻居。
     *
     * <p><b>为什么不能直接取最近的 m 个</b>：那样邻居会聚在同一个方向，
     * 查询时容易一头扎进局部最优出不来。这里加了多样性约束 ——
     * 只有当候选 {@code e} 距离查询点<b>比距离任一已选邻居都更近</b>时才收它。
     *
     * <p>不足 {@code m} 时用被丢弃候选中最近的补齐（论文的
     * {@code keepPrunedConnections}），保证图上连通度不至于太差。
     *
     * <p>参数是原始数组而不是 {@code List<SearchResult>}：建图路径也不装箱，
     * 堆里 drain 出来的顺序已经按「分数降序、同分 id 升序」排好。
     *
     * @param ids     候选内部节点号
     * @param scores  与 query 的相似度
     * @param count   有效元素个数
     * @param m       最多选几个
     */
    private int[] selectNeighborsHeuristic(int[] ids, float[] scores, int count, int m) {
        if (count <= 0 || m <= 0) {
            return new int[0];
        }
        sortDescending(ids, scores, count);

        int[] selected = new int[Math.min(m, count)];
        int[] discarded = new int[count];
        int selectedCount = 0;
        int discardedCount = 0;

        for (int i = 0; i < count; i++) {
            if (selectedCount >= m) {
                discarded[discardedCount++] = ids[i];
                continue;
            }

            boolean addsNewDirection = true;
            for (int j = 0; j < selectedCount; j++) {
                // candidate 与已选邻居的相似度若高于它与 query 的相似度，
                // 说明它已经被已选邻居"覆盖"了，收进来只是冗余
                if (similarityNodes(ids[i], selected[j]) > scores[i]) {
                    addsNewDirection = false;
                    break;
                }
            }

            if (addsNewDirection) {
                selected[selectedCount++] = ids[i];
            } else {
                discarded[discardedCount++] = ids[i];
            }
        }

        // keepPrunedConnections：连通度兜底
        for (int i = 0; i < discardedCount && selectedCount < m; i++) {
            selected[selectedCount++] = discarded[i];
        }
        return Arrays.copyOf(selected, selectedCount);
    }

    /** 小数组插入排序：分数降序、同分 id 升序（与 SearchResult 的排序一致）。 */
    private static void sortDescending(int[] ids, float[] scores, int count) {
        for (int i = 1; i < count; i++) {
            int id = ids[i];
            float score = scores[i];
            int j = i - 1;
            while (j >= 0
                    && (scores[j] < score || (scores[j] == score && ids[j] > id))) {
                ids[j + 1] = ids[j];
                scores[j + 1] = scores[j];
                j--;
            }
            ids[j + 1] = id;
            scores[j + 1] = score;
        }
    }

    // =====================================================================
    // 辅助
    // =====================================================================

    /**
     * 取下一个访问令牌（线程本地）。
     *
     * <p>版本号戳的关键在于"不用清空数组"：只要换一个令牌，
     * 上一轮的标记自然就全部失效了。代价是 int 会耗尽 ——
     * 真到 21 亿次搜索时把数组清零并从头开始，实际不可能触发，
     * 但必须处理，否则会变成静默的漏访问。
     */
    private int nextVisitToken(VisitedScratch scratch) {
        if (++scratch.token == Integer.MAX_VALUE) {
            Arrays.fill(scratch.visited, 0);
            scratch.token = 1;
        }
        return scratch.token;
    }

    /**
     * 抽样层高。服从几何分布，期望值随 {@code 1/ln(m)} 衰减 ——
     * 这保证了上层节点数指数级减少，形成"金字塔"结构。
     */
    private int randomLevel() {
        double r = random.nextDouble();
        if (r == 0.0) {
            r = Double.MIN_VALUE; // 避免 log(0) = -Infinity
        }
        int level = (int) Math.floor(-Math.log(r) * params.levelMultiplier());
        return Math.min(level, HnswParams.MAX_LEVEL_CAP);
    }

    private void validate(float[] vector) {
        if (vector == null) {
            throw new IllegalArgumentException("向量不能为 null");
        }
        if (vector.length != dimension) {
            throw new IllegalArgumentException(
                    "向量维度不匹配: 期望 " + dimension + "，实际 " + vector.length);
        }
        // NaN/Infinity 必须在这里拒绝：内积不会抛异常，只会让比较静默失效。
        // 归一化遇到 NaN 后整条向量会变成 NaN，排序结果不可预测。
        for (float value : vector) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("向量包含非有限值（NaN/Infinity）");
            }
        }
    }

    // =====================================================================
    // 持久化
    // =====================================================================

    /**
     * 把索引写成快照文件。
     *
     * <p>只写<b>已用的部分</b>：容量是按 2 的幂增长的（10 万节点时实际容量 131072），
     * 按容量写会多存 31% 的空白字节。截断到 {@code nodeCount} 之后，
     * 文件大小正好等于数据本身，加载后需要扩容再重新增长即可。
     *
     * <p>持读锁期间做拷贝：写盘可能耗时几百毫秒，不能让写线程等这么久；
     * 而快照本身必须是某个一致的时间点，所以拷贝在锁内、落盘在锁外。
     */
    public void writeTo(Path path) throws IOException {
        HnswSnapshot.Data snapshot;
        lock.readLock().lock();
        try {
            int maxLinks0 = params.mMax0();
            snapshot = new HnswSnapshot.Data(
                    dimension,
                    params.m(),
                    params.efConstruction(),
                    params.levelMultiplier(),
                    quantScale,
                    nodeCount,
                    entryPoint,
                    maxLevel,
                    upperStoreSize,
                    vectorStore == null ? null : Arrays.copyOf(vectorStore, nodeCount * dimension),
                    quantizedStore == null ? null : Arrays.copyOf(quantizedStore, nodeCount * dimension),
                    Arrays.copyOf(externalIdStore, nodeCount),
                    Arrays.copyOf(levelStore, nodeCount),
                    Arrays.copyOf(layer0Links, nodeCount * maxLinks0),
                    Arrays.copyOf(layer0Count, nodeCount),
                    Arrays.copyOf(upperStore, upperStoreSize),
                    Arrays.copyOf(upperOffset, nodeCount));
        } finally {
            lock.readLock().unlock();
        }
        // 落盘放在锁外：拷贝完成时快照已经是一致的时间点了
        HnswSnapshot.write(path, snapshot);
    }

    /**
     * 从快照文件恢复索引。
     *
     * <p>参数（m / efConstruction / dimension）都来自文件本身，而不是当前配置 ——
     * 这样即使配置改了，也能把老索引原样读回来，再由调用方决定是否接受。
     * 是否匹配由调用方校验（{@code VectorIndexManager} 会比对配置里的维度）。
     */
    public static HnswIndex readFrom(Path path) throws IOException {
        HnswSnapshot.Data data = HnswSnapshot.read(path);
        HnswParams params = new HnswParams(data.m(), data.efConstruction(), data.levelMultiplier());
        // 精度跟着文件走：快照里是 int8，就必须用 SQ8 模式恢复，
        // 否则会拿 float 布局去解释 int8 字节，读出满屏垃圾
        Quantization quantization = data.quantizedStore() != null ? Quantization.SQ8 : Quantization.NONE;
        // 按快照里的节点数一次分配到位：先分配 INITIAL_CAPACITY 再扩容等于
        // 把最大的一块内存（向量存储）分配两次，10 万点 × 512 维就是 200 MB 的浪费。
        int capacityNeeded = Math.max(data.nodeCount(), INITIAL_CAPACITY);
        // 随机种子从节点数派生：恢复后再插入时不会和「从零建图」共用同一串
        // 随机层高序列。它仍然是确定性的 —— 同一份快照恢复两次结果一致。
        long restoreSeed = 42L + data.nodeCount();
        HnswIndex index = new HnswIndex(
                data.dimension(), params, restoreSeed, quantization, capacityNeeded);
        index.restore(data);
        return index;
    }

    /** 把读回的数据装进各字段。容量已在构造器里按 nodeCount 分配好，这里不再分配。 */
    private void restore(HnswSnapshot.Data data) {
        if (capacity < data.nodeCount()) {
            // 防御：正常路径不会走到这里（readFrom 已经按 nodeCount 分配）
            allocate(Math.max(data.nodeCount(), INITIAL_CAPACITY));
        }
        ensureUpperStore(Math.max(data.upperStoreSize(), INITIAL_UPPER_STORE));

        // 刻度必须在解压之前恢复 —— 否则后面所有距离都会用错的编码解释
        if (data.quantScale() > 0) {
            this.quantScale = data.quantScale();
            this.invQuantScale = 1f / quantScale;
        }

        if (quantization == Quantization.SQ8) {
            System.arraycopy(data.quantizedStore(), 0, quantizedStore, 0,
                    data.nodeCount() * dimension);
        } else {
            System.arraycopy(data.vectorStore(), 0, vectorStore, 0, data.nodeCount() * dimension);
        }
        System.arraycopy(data.externalIdStore(), 0, externalIdStore, 0, data.nodeCount());
        System.arraycopy(data.levelStore(), 0, levelStore, 0, data.nodeCount());
        System.arraycopy(data.layer0Links(), 0, layer0Links, 0,
                data.nodeCount() * params.mMax0());
        System.arraycopy(data.layer0Count(), 0, layer0Count, 0, data.nodeCount());
        System.arraycopy(data.upperStore(), 0, upperStore, 0, data.upperStoreSize());
        System.arraycopy(data.upperOffset(), 0, upperOffset, 0, data.nodeCount());

        this.upperStoreSize = data.upperStoreSize();
        this.nodeCount = data.nodeCount();
        this.entryPoint = data.entryPoint();
        this.maxLevel = data.maxLevel();

        // 重建「业务 id → 节点」索引：恢复后继续 add() 时才能识别重复 id
        idToNode.clear();
        for (int node = 0; node < data.nodeCount(); node++) {
            idToNode.put(externalIdStore[node], node);
        }
    }

    /**
     * 压实用的快照：在<b>短暂的读锁</b>内把存活节点的 id 与向量拷出来。
     *
     * <p>为什么返回副本而不是让调用方直接遍历：建新图要一百多秒，
     * 期间必须让读请求继续跑。持读锁遍历全图等于把 113 秒的停顿原样搬过来；
     * 这里只锁住「拷贝」这一小段（10 万 × 512 维约 200 MB memcpy），
     * 拷完立刻释放，新图的构建完全在锁外进行。
     *
     * @param isDeleted 墓碑判定；{@code null} 表示全部保留
     */
    public List<Entry> snapshotLiveEntries(IntPredicate isDeleted) {
        lock.readLock().lock();
        try {
            List<Entry> entries = new ArrayList<>(nodeCount);
            for (int node = 0; node < nodeCount; node++) {
                int externalId = externalIdStore[node];
                if (isDeleted != null && isDeleted.test(externalId)) {
                    continue;
                }
                float[] vector = new float[dimension];
                readVector(node, vector);
                entries.add(new Entry(externalId, vector));
            }
            return entries;
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 压实快照里的一条：业务 id + 原始向量（SQ8 索引里是解码后的值）。 */
    public record Entry(int id, float[] vector) {
    }

    // =====================================================================
    // 观测（供压测报告与测试使用）
    // =====================================================================

    @Override
    public int size() {
        return nodeCount;
    }

    @Override
    public int dimension() {
        return dimension;
    }

    @Override
    public String name() {
        return quantization == Quantization.SQ8 ? "hnsw-sq8" : "hnsw";
    }

    /**
     * {@inheritDoc}
     *
     * <p>节点在扁平数组里的位置是 {@code node * dimension}，所以每取一个节点
     * 都要把那段切出来拷成一个独立数组 —— 回调拿到的是副本，改它不会影响索引。
     *
     * <p>整个遍历在读锁内完成，看到的是某一时刻的一致快照：压实过程中索引
     * 仍在对外提供服务，不能让人看到「边已经加了一半」的图。
     */
    @Override
    public void forEach(IndexedVector visitor) {
        lock.readLock().lock();
        try {
            for (int node = 0; node < nodeCount; node++) {
                float[] vector = new float[dimension];
                readVector(node, vector);
                visitor.accept(externalIdStore[node], vector);
            }
        } finally {
            lock.readLock().unlock();
        }
    }

    public HnswParams params() {
        return params;
    }

    /** 向量存储精度。f32 索引返回 {@link Quantization#NONE}。 */
    public Quantization quantization() {
        return quantization;
    }

    /** 图的最大层号，即入口点所在层。 */
    public int maxLevel() {
        return maxLevel;
    }

    /** 指定节点的最高层号。 */
    public int levelOf(int nodeId) {
        lock.readLock().lock();
        try {
            return levelStore[nodeId];
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 全图总边数（含各层，反向边单独计数）。 */
    public long totalLinkCount() {
        lock.readLock().lock();
        try {
            long total = 0;
            for (int node = 0; node < nodeCount; node++) {
                total += layer0Count[node];
            }
            int stride = params.m() + 1;
            for (int node = 0; node < nodeCount; node++) {
                int offset = upperOffset[node];
                if (offset < 0) {
                    continue;
                }
                int levels = levelStore[node];
                for (int l = 1; l <= levels; l++) {
                    total += upperStore[offset + (l - 1) * stride];
                }
            }
            return total;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 各层「最高层恰好是本层」的节点数（层高分布）。index 即层号。
     *
     * <p>注意它与 {@link #layerPopulation()} 的区别：本方法数的是
     * 「最高层正好是 l」，而 layerPopulation 数的是「至少达到 l 层」。
     */
    public int[] levelHistogram() {
        lock.readLock().lock();
        try {
            int[] histogram = new int[maxLevel + 1];
            for (int node = 0; node < nodeCount; node++) {
                histogram[levelStore[node]]++;
            }
            return histogram;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 各层实际「存在」的节点数（累计口径）。index 即层号。
     *
     * <p>HNSW 中每个节点都存在于从 0 到它自身层高的<b>所有</b>层，
     * 所以 population[0] 恒等于总节点数，且逐层递减。这是金字塔的真实形状。
     */
    public int[] layerPopulation() {
        lock.readLock().lock();
        try {
            int[] population = new int[maxLevel + 1];
            for (int node = 0; node < nodeCount; node++) {
                for (int l = 0; l <= levelStore[node]; l++) {
                    population[l]++;
                }
            }
            return population;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 存储占用估算（字节）。
     *
     * <p>这是<b>估算</b>，只统计索引自身的 7 个数组，不含对象头与对齐填充，
     * 也<b>不含线程本地的访问标记</b>（那部分按线程数计，不属于索引本身）。
     *
     * <p>它的价值在于和改造前的对象化布局做对比：那时 10 万节点会产生
     * 约 30 万个对象，现在的对象数是常数级。
     */
    public long estimatedBytes() {
        lock.readLock().lock();
        try {
            int bytesPerVector = quantization == Quantization.SQ8
                    ? quantization.bytesPerVector(dimension)
                    : dimension * Float.BYTES;
            return (long) capacity * bytesPerVector
                    + (long) capacity * Integer.BYTES      // externalIdStore
                    + (long) capacity                       // levelStore
                    + (long) capacity * params.mMax0() * Integer.BYTES
                    + (long) capacity * Short.BYTES         // layer0Count
                    + (long) capacity * Integer.BYTES       // upperOffset
                    + (long) upperStoreSize * Integer.BYTES;
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 当前已分配的节点槽位数（容量），用于观察扩容行为。 */
    public int capacity() {
        return capacity;
    }
}
