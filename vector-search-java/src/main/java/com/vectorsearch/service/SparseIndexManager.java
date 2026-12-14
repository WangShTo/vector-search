package com.vectorsearch.service;

import com.vectorsearch.core.SearchResult;
import com.vectorsearch.core.bm25.Bm25Index;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * 稀疏（BM25）索引的生命周期管理。
 *
 * <h2>为什么 BM25 不需要单独快照</h2>
 * 向量索引必须落盘，是因为<b>建图很贵</b>（10 万点要 113 秒）。
 * 而 BM25 的构建只是「分词 + 往倒排表塞词频」，比建图便宜几个数量级。
 *
 * <p>既然 {@link DocumentStore} 已经把原文持久化了，启动时<b>从原文重建 BM25</b>
 * 就够了 —— 不需要再造一套快照格式、多维护一份文件、还要保证两份数据一致。
 * 少一份需要同步的状态，就少一类 bug。
 *
 * <p>这是「用更简单的方案解决同一个问题」的一个典型例子：
 * 不是所有需要持久化的东西都值得单独序列化，有时候重新算一遍更快也更省心。
 *
 * <h2>原子重建：不 clear 活索引</h2>
 *
 * <p>旧的 {@code rebuildFromDocuments()} 先 {@code index.clear()} 再逐篇 add：
 * 在几万篇的规模上重建要几百毫秒到几秒，这段时间<b>所有 BM25 查询都返回空</b>。
 * 而且重建不是原子的，查到的可能是「只装了一半」的倒排表。
 *
 * <p>现在改成：<b>新起一个 Bm25Index 在锁外构建</b>，期间并发 {@link #add} 的
 * 增量记录到 delta 队列；构建完在交换锁内回放 delta，再一次性
 * {@code volatile index = fresh}。活索引从头到尾都完整可用，读者要么看到旧索引、
 * 要么看到新索引，看不到中间态。
 *
 * <h2>为什么等 ApplicationReadyEvent 再重建</h2>
 * BM25 的数据来源是 {@link DocumentStore}，而原文是
 * {@link VectorIndexManager} 在 {@code @PostConstruct} 里加载的。
 * {@code @PostConstruct} 之间的执行顺序没有可靠保证，
 * 所以这里等容器完全就绪之后再重建，避免读到还没加载完的文档。
 */
@Component
public class SparseIndexManager {

    private static final Logger log = LoggerFactory.getLogger(SparseIndexManager.class);

    /** volatile：换索引是对读者的唯一可见变化，必须立刻生效。 */
    private volatile Bm25Index index = new Bm25Index();

    private final DocumentStore documentStore;

    /**
     * 交换锁：add 持读锁（可并发），重建只在「安装 delta 队列」和
     * 「回放 + 换引用」两个极短的临界区里持写锁。构建本身不持锁。
     */
    private final ReentrantReadWriteLock swapLock = new ReentrantReadWriteLock();

    /** 重建期间记录并发写入；不在重建时为 null。 */
    private volatile DeltaBuffer deltaBuffer;

    public SparseIndexManager(DocumentStore documentStore) {
        this.documentStore = documentStore;
    }

    /** 重建期间的一条增量。 */
    private record Delta(int id, String text) {
    }

    private static final class DeltaBuffer {
        private final Queue<Delta> deltas = new ConcurrentLinkedQueue<>();

        void record(int id, String text) {
            deltas.add(new Delta(id, text));
        }

        void replayInto(Bm25Index target) {
            for (Delta delta : deltas) {
                target.add(delta.id(), delta.text());
            }
        }
    }

    /**
     * 容器就绪后从已加载的文档重建 BM25 索引。
     *
     * <p>首次启动或没有快照时文档为空，这里就是一次空操作 ——
     * 之后通过 {@link #add} 增量追加即可。
     */
    @EventListener(ApplicationReadyEvent.class)
    public void rebuildFromDocuments() {
        long start = System.nanoTime();

        // 新一轮重建：先在交换锁内装上 delta 队列。
        // 此刻之后进来的 add 都会被记录下来（同时也写进旧索引，查询不受影响）。
        Bm25Index fresh = new Bm25Index();
        DeltaBuffer buffer = new DeltaBuffer();
        swapLock.writeLock().lock();
        try {
            deltaBuffer = buffer;
        } finally {
            swapLock.writeLock().unlock();
        }

        // 构建完全在锁外：DocumentStore.forEach 自己会先拍快照再回调，
        // 不会持着 DocumentStore 的锁跑完整库分词。
        documentStore.forEach(fresh::add);

        // 交换：回放重建期间的新增/更新，然后原子替换引用。
        // 回放期间 add 被写锁挡住，所以「最后一条写入」一定在 fresh 里。
        swapLock.writeLock().lock();
        try {
            buffer.replayInto(fresh);
            index = fresh;
            deltaBuffer = null;
        } finally {
            swapLock.writeLock().unlock();
        }

        long millis = (System.nanoTime() - start) / 1_000_000L;
        Bm25Index current = index;
        if (current.size() == 0) {
            log.info("BM25 稀疏索引为空（尚未灌入文档，或快照里没有原文）");
            return;
        }
        log.info("BM25 稀疏索引已重建: {} 篇文档, {} 个词条, 平均文档长度 {} 个 token, 耗时 {} ms",
                current.size(), current.termCount(),
                String.format("%.1f", current.averageDocumentLength()), millis);
    }

    /**
     * 增量写入。
     *
     * <p>重建进行中时同时写进 delta 队列：旧索引继续服务查询，
     * 新索引构建完会把这条补上，不会丢。
     */
    public void add(int id, String text) {
        swapLock.readLock().lock();
        try {
            index.add(id, text);
            // 写进旧索引成功后再记录 delta；读锁保证回放/换引用不会与本步交错
            DeltaBuffer buffer = deltaBuffer;
            if (buffer != null) {
                buffer.record(id, text);
            }
        } finally {
            swapLock.readLock().unlock();
        }
    }

    public List<SearchResult> search(String query, int k) {
        return index.search(query, k);
    }

    /** 带原生过滤的 BM25：谓词直接下推到倒排表打分阶段。 */
    public List<SearchResult> search(String query, int k,
                                     java.util.function.IntPredicate filter) {
        return index.search(query, k, filter);
    }

    public int size() {
        return index.size();
    }

    public int termCount() {
        return index.termCount();
    }

    public double averageDocumentLength() {
        return index.averageDocumentLength();
    }

    /**
     * 清空稀疏索引。
     *
     * <p>这里必须换成一个全新的实例，而不是 {@code index.clear()}：
     * 交换锁内替换引用之后，正在跑的查询仍然拿着旧引用跑完，
     * 不会在遍历倒排表的中途被另一个线程清空。
     */
    public void clear() {
        swapLock.writeLock().lock();
        try {
            index = new Bm25Index();
            deltaBuffer = null;
        } finally {
            swapLock.writeLock().unlock();
        }
    }
}
