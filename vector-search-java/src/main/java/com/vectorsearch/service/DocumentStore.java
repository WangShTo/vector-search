package com.vectorsearch.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * 文档原文存储 —— 知识库的「数据表」。
 *
 * <p>索引里只有向量，检索结果只有 id 和分数 —— 但用户要看到的是原文。
 * 这一层负责 id → 原文的映射，并且可以落盘。
 *
 * <h2>为什么用 JSONL 而不是二进制</h2>
 * 向量和图是定长数值数据，适合二进制（{@link com.vectorsearch.core.hnsw.HnswSnapshot}）；
 * 而原文是<b>变长 UTF-8 字符串</b>，二进制反而要自己处理长度前缀与编码边界。
 *
 * <p>JSONL（每行一个 JSON 对象）的好处：
 * <ul>
 *   <li>可以直接用文本工具查看和 diff，排查问题时不需写解析器</li>
 *   <li>写入是追加式的，不需要预知总长度</li>
 *   <li>坏掉一行只影响一行，不像二进制整体不可读</li>
 * </ul>
 *
 * <h2>删除为什么用墓碑（tombstone）</h2>
 * HNSW 图里删一个节点要拆掉它的所有边并修复连通性，BM25 的倒排表里也要
 * 从每个词的 posting list 里摘掉它 —— 两者都不便宜。
 *
 * <p>所以这里用<b>逻辑删除</b>：记录一个「已删除」标记，检索时过滤掉。
 * 代价是索引里仍然占着空间，要真正回收必须重建索引。这是搜索引擎的常见做法，
 * 不是偷懒 —— Lucene 也是靠 `.del` 文件做逻辑删除，靠段合并来回收。
 *
 * <h2>并发：一把读写锁管住六张表</h2>
 *
 * <p>{@code documents} / {@code metadata} / {@code deletedIds} / {@code sourceCounts} /
 * {@code totalCharacters} / {@code idSequence} 是<b>同一份事实的六个视角</b>。
 * 以前它们各自是 ConcurrentHashMap / AtomicLong，单看每个操作都线程安全，
 * 组合起来却不是：
 * <ul>
 *   <li>先 {@code put} 再 {@code remove} 的窗口里，计数会减两次；</li>
 *   <li>{@code purgeDeleted} 遍历墓碑时，另一个线程把同一个 id 重新 {@code put} 回来，
 *       墓碑清理会把刚写入的活文档删掉；</li>
 *   <li>{@code count() = documents.size() - deletedIds.size()} 在并发下可能为负。</li>
 * </ul>
 * 所以这里不再依赖每个容器的线性一致性，而是用一把 {@link ReentrantReadWriteLock}
 * 把「一次修改涉及的所有字段」包成一个原子步骤。读多写少的场景下，
 * 读锁之间仍然并行，代价可以接受。
 *
 * <h2>原子性</h2>
 * 先写唯一临时文件、强制刷盘，再原子改名，避免中途崩溃留下半个文件。
 */
@Component
public class DocumentStore {

    private static final Logger log = LoggerFactory.getLogger(DocumentStore.class);

    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    private final Map<Integer, String> documents = new HashMap<>();
    /**
     * 文档元数据：来源、导入时间。
     *
     * <p>为什么单独一张表、而不是把来源拼进原文：元数据是<b>过滤</b>的依据。
     * 带过滤的检索要先按来源圈出候选 id，这是按 id 的哈希查表，
     * 不能顺带把原文也读出来解析一遍 —— 那条路径在每次检索都会走。
     */
    private final Map<Integer, DocMeta> metadata = new HashMap<>();
    /**
     * 业务自定义元数据：任意 key -> value（例如 lang=java、tier=core）。
     * 与 {@link #metadata} 分开存，是为了保持 source/importedAt 这两个
     * 一等字段的类型稳定；过滤时两者会被合并成一个谓词。
     */
    private final Map<Integer, Map<String, String>> customMetadata = new HashMap<>();
    /**
     * 每个来源的存活文档数。
     *
     * <p>冗余维护一份计数，而不是每次去 {@code metadata} 里数 ——
     * 选择性是每次带过滤检索都要用的输入，十万篇上现数一遍是毫秒级，
     * 比检索本身还贵。
     */
    private final Map<String, Integer> sourceCounts = new HashMap<>();
    /** 逻辑删除标记。检索时过滤，重建索引时才真正回收。 */
    private final Set<Integer> deletedIds = new HashSet<>();
    private long totalCharacters;
    /** 自增 id 生成器，保证上传新文档时不会和已有 id 撞车。 */
    private int idSequence;
    private final ObjectMapper objectMapper;

    public DocumentStore(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    /**
     * 分配一个新 id。
     *
     * <p>上传的文档没有外部 id，由服务端分配。用「当前最大值 + 1」而不是
     * 文档数量，否则删掉几篇之后新 id 就会和已存在的撞上。
     *
     * @throws IllegalStateException id 已用到 {@link Integer#MAX_VALUE}，再自增会回绕成负数
     */
    public int nextId() {
        lock.writeLock().lock();
        try {
            if (idSequence >= Integer.MAX_VALUE) {
                throw new IllegalStateException(
                        "文档 id 已耗尽（达到 Integer.MAX_VALUE），无法继续分配新 id");
            }
            return ++idSequence;
        } finally {
            lock.writeLock().unlock();
        }
    }

    public void put(int id, String text) {
        put(id, text, DocMeta.unknown());
    }

    public void put(int id, String text, DocMeta meta) {
        put(id, text, meta, Map.of());
    }

    /**
     * 写入文档并附带自定义元数据。
     *
     * <p>老的 3 参/2 参重载保留，等价于 metadata 为空 Map —— JSONL 老文件
     * 没有 metadata 字段时走的就是这条路径。
     */
    public void put(int id, String text, DocMeta meta, Map<String, String> documentMetadata) {
        if (text == null) {
            return;
        }
        DocMeta effective = meta == null ? DocMeta.unknown() : meta;
        Map<String, String> effectiveMetadata = normalizeMetadata(documentMetadata);
        lock.writeLock().lock();
        try {
            String previous = documents.put(id, text);
            DocMeta previousMeta = metadata.put(id, effective);
            customMetadata.put(id, effectiveMetadata);
            // 关键顺序：先看它原来是不是墓碑。
            // 墓碑在 remove() 时已经扣过一次长度和来源计数；如果这里再按
            // 「有旧值就扣」处理，重新插入一个已删除 id 会 double-subtract，
            // totalCharacters 直接变成负数。
            boolean wasDeleted = deletedIds.remove(id);
            if (previous != null && !wasDeleted) {
                totalCharacters -= previous.length();
                if (previousMeta != null) {
                    adjustSourceCount(previousMeta.source(), -1);
                }
            }
            totalCharacters += text.length();
            adjustSourceCount(effective.source(), 1);

            // 让 id 序列永远领先于已有的最大 id（恢复快照后也能正确续号）
            if (id > idSequence) {
                idSequence = id;
            }
        } finally {
            lock.writeLock().unlock();
        }
    }

    /** 元数据（来源、导入时间）。未知时返回占位值，不返回 null。 */
    public DocMeta metadataOf(int id) {
        lock.readLock().lock();
        try {
            return metadata.getOrDefault(id, DocMeta.unknown());
        } finally {
            lock.readLock().unlock();
        }
    }

    public String sourceOf(int id) {
        return metadataOf(id).source();
    }

    /** 自定义元数据（不可变副本）；没有时返回空 Map，不返回 null。 */
    public Map<String, String> customMetadataOf(int id) {
        lock.readLock().lock();
        try {
            return customMetadata.getOrDefault(id, Map.of());
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 元数据 key 的覆盖统计，供 /api/stats 展示「有哪些可过滤的字段」。
     * 只统计存活文档；source 作为一等字段也计入。
     */
    public Map<String, Integer> metadataKeys() {
        lock.readLock().lock();
        try {
            Map<String, Integer> counts = new java.util.TreeMap<>();
            for (Map.Entry<Integer, String> entry : documents.entrySet()) {
                if (deletedIds.contains(entry.getKey())) {
                    continue;
                }
                counts.merge("source", 1, Integer::sum);
                for (String key : customMetadata.getOrDefault(entry.getKey(), Map.of()).keySet()) {
                    counts.merge(key, 1, Integer::sum);
                }
            }
            return counts;
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 组合过滤：AND across keys，OR across values within a key。
     *
     * <p>{@code sources} 与 {@code filters.get("source")} 同时给出时取并集，
     * 因为来源在语义上就是同一个 key 的多个可选值。
     */
    public boolean matchesFilters(int id, List<String> sources, Map<String, List<String>> filters) {
        lock.readLock().lock();
        try {
            if (!documents.containsKey(id) || deletedIds.contains(id)) {
                return false;
            }
            return matchesLocked(id, sources, filters);
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 存活文档中满足组合过滤的条数。用于选择性 / 低选择性线性扫描判断。 */
    public int countMatchingLive(List<String> sources, Map<String, List<String>> filters) {
        lock.readLock().lock();
        try {
            int matching = 0;
            for (Map.Entry<Integer, String> entry : documents.entrySet()) {
                int id = entry.getKey();
                if (!deletedIds.contains(id) && matchesLocked(id, sources, filters)) {
                    matching++;
                }
            }
            return matching;
        } finally {
            lock.readLock().unlock();
        }
    }

    private boolean matchesLocked(int id, List<String> sources, Map<String, List<String>> filters) {
        java.util.Set<String> wantedSources = new java.util.LinkedHashSet<>();
        if (sources != null) {
            for (String source : sources) {
                if (source != null && !source.isBlank()) {
                    wantedSources.add(source.trim());
                }
            }
        }
        List<String> filterSources = filters == null ? null : filters.get("source");
        if (filterSources != null) {
            for (String source : filterSources) {
                if (source != null && !source.isBlank()) {
                    wantedSources.add(source.trim());
                }
            }
        }
        String actualSource = metadata.getOrDefault(id, DocMeta.unknown()).source();
        if (!wantedSources.isEmpty() && !wantedSources.contains(actualSource)) {
            return false;
        }

        if (filters != null) {
            for (Map.Entry<String, List<String>> entry : filters.entrySet()) {
                String key = entry.getKey();
                if (key == null || key.isBlank() || "source".equals(key)) {
                    continue;
                }
                List<String> wantedValues = entry.getValue();
                if (wantedValues == null || wantedValues.isEmpty()) {
                    continue;
                }
                String actualValue = customMetadata.getOrDefault(id, Map.of()).get(key);
                if (actualValue == null || !wantedValues.contains(actualValue)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static Map<String, String> normalizeMetadata(Map<String, String> raw) {
        if (raw == null || raw.isEmpty()) {
            return Map.of();
        }
        Map<String, String> normalized = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, String> entry : raw.entrySet()) {
            String key = entry.getKey();
            String value = entry.getValue();
            if (key == null || key.isBlank() || value == null) {
                continue;
            }
            normalized.put(key.trim(), value);
        }
        return Map.copyOf(normalized);
    }

    /**
     * 各来源的<b>存活</b>文档数，按来源名排序。
     *
     * <p>维护成计数器而不是每次遍历：过滤检索要靠它算选择性
     * （匹配文档数 / 总数），那条路径在每次检索都会走 ——
     * 十万篇的库上现数一遍是毫秒级开销，比检索本身还贵。
     */
    public Map<String, Integer> sourceCounts() {
        lock.readLock().lock();
        try {
            Map<String, Integer> counts = new java.util.TreeMap<>();
            for (Map.Entry<String, Integer> entry : sourceCounts.entrySet()) {
                if (entry.getValue() > 0) {
                    counts.put(entry.getKey(), entry.getValue());
                }
            }
            return counts;
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 调用方必须已持有写锁。 */
    private void adjustSourceCount(String source, int delta) {
        sourceCounts.merge(source, delta, Integer::sum);
    }

    /** 取原文。已删除的文档对调用方不可见。 */
    public Optional<String> get(int id) {
        lock.readLock().lock();
        try {
            if (deletedIds.contains(id)) {
                return Optional.empty();
            }
            return Optional.ofNullable(documents.get(id));
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 这个 id 是否被逻辑删除。检索时用来过滤命中。 */
    public boolean isDeleted(int id) {
        lock.readLock().lock();
        try {
            return deletedIds.contains(id);
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 逻辑删除一篇文档。
     *
     * @return 是否真的删掉了一篇（重复删除返回 false）
     */
    public boolean remove(int id) {
        lock.writeLock().lock();
        try {
            String text = documents.get(id);
            if (text == null || !deletedIds.add(id)) {
                return false;
            }
            // 同一个 id 只能被扣一次：deletedIds.add 的返回值就是「这次才删掉」的证据
            totalCharacters -= text.length();
            DocMeta meta = metadata.getOrDefault(id, DocMeta.unknown());
            adjustSourceCount(meta.source(), -1);
            return true;
        } finally {
            lock.writeLock().unlock();
        }
    }

    /** 存活文档数（不含墓碑）。永远 >= 0 —— 并发下也不能把负数暴露出去。 */
    public int count() {
        lock.readLock().lock();
        try {
            return Math.max(0, documents.size() - deletedIds.size());
        } finally {
            lock.readLock().unlock();
        }
    }

    /** 含墓碑的总数，用于展示「逻辑删除占了多少」。 */
    public int totalCount() {
        lock.readLock().lock();
        try {
            return documents.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    public int deletedCount() {
        lock.readLock().lock();
        try {
            return deletedIds.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 把墓碑真正删掉：从 map 里移除那些被逻辑删除的文档，并清空删除集合。
     *
     * <p>配合 {@code VectorIndexManager.compact()} 使用。压缩之前 {@code deletedIds}
     * 还留着这些 id，是为了让 {@link #getAll()} / {@link #list} 和检索结果继续把它们藏起来；
     * 一旦索引重建完成、墓碑已经不在新图里，这些 id 就没有存在意义了 ——
     * 继续留着只会让 {@link #count()} 与真实占用越来越对不上。
     *
     * <p><b>不可逆</b>：清掉之后无法恢复原文。
     *
     * @return 实际清掉的条数
     */
    public int purgeDeleted() {
        return purgeDeleted(deletedIds);
    }

    /**
     * 只清掉指定的一批墓碑。
     *
     * <p><b>为什么需要这一版</b>：压实是「先按存活文档重建索引、再清墓碑」两段，
     * 中间不是原子的。如果这里无脑清空 {@code deletedIds}，那么在重建之后、
     * 清理之前刚被删掉的文档也会被一起清掉 —— 它的原文没了，但它<b>已经被
     * 重建进新图了</b>（重建时它还活着）。结果就是图里挂着一个查不到原文的死节点：
     * 检索返回一个 id，界面上却是空白。
     *
     * <p>所以压实方必须先拍下「我这次重建排除了哪些 id」，只清这一批。
     * 之后新来的删除继续以墓碑形式留着，下次压实再处理 —— 它们在检索时
     * 本来就会被过滤掉，不会泄漏。
     *
     * <p><b>与 put 的竞争</b>：整个清理在写锁内完成。如果某个 id 在压实期间被
     * 重新 put 回来，{@code deletedIds.remove(id)} 会失败（put 已经把它移出墓碑集合），
     * 于是这里不会碰它 —— 刚插入的活文档不会被误删。
     *
     * @param ids 调用方确认「已不在新索引里」的那些 id
     * @return 实际清掉的条数
     */
    public int purgeDeleted(java.util.Collection<Integer> ids) {
        if (ids == null || ids.isEmpty()) {
            return 0;
        }
        lock.writeLock().lock();
        try {
            List<Integer> snapshot = new ArrayList<>(ids);
            int purged = 0;
            for (int id : snapshot) {
                // 只有仍然是墓碑的才清：如果中途被重新 put 回来，它是活文档，不能动
                if (!deletedIds.remove(id)) {
                    continue;
                }
                // 不调整 totalCharacters：文档在 remove() 那一刻就已经减过了，
                // 这里只是把残留的原文丢掉，不能再减一次。
                if (documents.remove(id) != null) {
                    purged++;
                }
                // 来源计数同理，remove() 时已经减过，这里只清元数据本身
                metadata.remove(id);
                customMetadata.remove(id);
            }
            return purged;
        } finally {
            lock.writeLock().unlock();
        }
    }

    /** 当前墓碑 id 的快照，供压实方「只清自己排除过的那批」。 */
    public Set<Integer> deletedIdSnapshot() {
        lock.readLock().lock();
        try {
            return Set.copyOf(deletedIds);
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 分页列出存活的文档，按 id 升序。
     *
     * @param keyword 为空则不过滤；否则在原文里做大小写不敏感的子串匹配。
     *                <b>这是管理页的过滤器，不是检索</b> —— 它故意做得朴素，
     *                免得让人误以为这就是语义搜索。
     */
    public Page list(int offset, int limit, String keyword) {
        String needle = keyword == null ? "" : keyword.trim().toLowerCase();
        lock.readLock().lock();
        try {
            List<Integer> ids = new ArrayList<>();
            for (Map.Entry<Integer, String> entry : documents.entrySet()) {
                int id = entry.getKey();
                if (deletedIds.contains(id)) {
                    continue;
                }
                String text = entry.getValue();
                if (text == null) {
                    // 防御：写入路径不允许 null，但历史数据/坏文件可能带进来。
                    // list() 返回 null 会让前端整页渲染失败，宁可跳过这一条。
                    continue;
                }
                if (!needle.isEmpty() && !text.toLowerCase().contains(needle)) {
                    continue;
                }
                ids.add(id);
            }
            ids.sort(null);

            int from = Math.min(Math.max(offset, 0), ids.size());
            int to = Math.min(from + Math.max(limit, 0), ids.size());
            List<DocumentView> items = new ArrayList<>(to - from);
            for (int i = from; i < to; i++) {
                int id = ids.get(i);
                String text = documents.get(id);
                if (text == null) {
                    continue;
                }
                items.add(new DocumentView(id, text, sourceOf(id),
                        customMetadata.getOrDefault(id, Map.of())));
            }
            return new Page(ids.size(), from, limit, items);
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * 遍历全部<b>存活</b>原文。
     *
     * <p>先在读锁内拷贝 (id, text) 列表，释放锁后再回调：BM25 重建要遍历整库，
     * 持着读锁回调等于把写操作阻塞在整个重建期间。原文是不可变字符串，
     * 拷出来之后就不会再变。
     */
    public void forEach(java.util.function.BiConsumer<Integer, String> action) {
        List<SnapshotEntry> entries = new ArrayList<>();
        lock.readLock().lock();
        try {
            for (Map.Entry<Integer, String> entry : documents.entrySet()) {
                if (!deletedIds.contains(entry.getKey()) && entry.getValue() != null) {
                    entries.add(new SnapshotEntry(entry.getKey(), entry.getValue()));
                }
            }
        } finally {
            lock.readLock().unlock();
        }
        for (SnapshotEntry entry : entries) {
            action.accept(entry.id(), entry.text());
        }
    }

    public long totalCharacters() {
        lock.readLock().lock();
        try {
            return totalCharacters;
        } finally {
            lock.readLock().unlock();
        }
    }

    public void clear() {
        lock.writeLock().lock();
        try {
            documents.clear();
            metadata.clear();
            customMetadata.clear();
            sourceCounts.clear();
            deletedIds.clear();
            totalCharacters = 0;
            idSequence = 0;
        } finally {
            lock.writeLock().unlock();
        }
    }

    // =====================================================================
    // 持久化
    // =====================================================================

    /**
     * 把所有原文写成 JSONL。每行一个 {@code {"id":..,"text":"..","deleted":..}}。
     *
     * <p>墓碑也要写出去 —— 否则重启后被删的文档会"复活"。
     *
     * <p>先用 {@link Files#createTempFile} 建唯一临时文件，写完
     * {@link FileChannel#force(boolean)} 刷盘，再原子改名。固定 {@code .tmp}
     * 会在并发落盘时互相截断。
     */
    public void save(Path path) throws IOException {
        // 在读锁内拍快照；序列化与写盘都在锁外，不阻塞 put/remove
        List<DocumentRecord> records = new ArrayList<>();
        lock.readLock().lock();
        try {
            for (Map.Entry<Integer, String> entry : documents.entrySet()) {
                int id = entry.getKey();
                String text = entry.getValue();
                if (text == null) {
                    continue;
                }
                DocMeta meta = metadata.getOrDefault(id, DocMeta.unknown());
                records.add(new DocumentRecord(
                        id, text, deletedIds.contains(id), meta.source(), meta.importedAt(),
                        customMetadata.getOrDefault(id, Map.of())));
            }
        } finally {
            lock.readLock().unlock();
        }

        Path target = path.toAbsolutePath().normalize();
        Path parent = target.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Path temp = Files.createTempFile(parent, target.getFileName().toString(), ".tmp");

        try {
            try (FileChannel channel = FileChannel.open(temp,
                    StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
                BufferedWriter writer = new BufferedWriter(
                        Channels.newWriter(channel, StandardCharsets.UTF_8));
                for (DocumentRecord record : records) {
                    writer.write(objectMapper.writeValueAsString(record));
                    writer.write('\n');
                }
                writer.flush();
                channel.force(true);
            }
        } catch (IOException | RuntimeException e) {
            Files.deleteIfExists(temp);
            throw e;
        }

        try {
            Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    /**
     * 从 JSONL 读回原文。
     *
     * <p>文件不存在时<b>静默返回</b>（首次启动的正常情况）；
     * 但单行解析失败会记警告并跳过该行，而不是整体失败 ——
     * 一万篇文档里坏掉一行，不该让整个索引起不来。
     *
     * <p>老格式（只有 id/text，没有 deleted 字段）也能读：缺省的布尔值就是 false。
     *
     * <p>先把所有行解析完，再在写锁内一次性替换状态：解析到一半失败不会留下
     * 「已经清空、只装了一半」的中间态。
     *
     * @return 成功读入的条数（含墓碑）
     */
    public int load(Path path) throws IOException {
        if (!Files.exists(path)) {
            return 0;
        }
        List<DocumentRecord> records = new ArrayList<>();
        int skipped = 0;

        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                try {
                    records.add(objectMapper.readValue(line, DocumentRecord.class));
                } catch (IOException e) {
                    skipped++;
                }
            }
        }

        lock.writeLock().lock();
        try {
            documents.clear();
            metadata.clear();
            customMetadata.clear();
            sourceCounts.clear();
            deletedIds.clear();
            totalCharacters = 0;
            idSequence = 0;
            for (DocumentRecord record : records) {
                if (record.text() == null) {
                    skipped++;
                    continue;
                }
                // 复用 put/remove 的语义（写锁可重入）：重复 id 会正确替换，
                // 墓碑也走同一条扣减路径，不会出现加载后计数对不上。
                // 老格式没有 source/importedAt 字段，Jackson 会给 null/0 —— DocMeta.of 负责兜底
                put(record.id(), record.text(),
                        DocMeta.of(record.source(), record.importedAt()),
                        record.metadata());
                if (record.deleted()) {
                    remove(record.id());
                }
            }
        } finally {
            lock.writeLock().unlock();
        }

        if (skipped > 0) {
            log.warn("文档原文加载完成，但有 {} 行无法解析，已跳过", skipped);
        }
        return records.size();
    }

    /**
     * JSONL 里的一行。字段名即序列化后的键名。
     *
     * <p>后续追加的字段在老文件里都是 null/0；{@code metadata} 缺失时
     * 读成 null，{@link #put} 会把它规范成空 Map。
     */
    record DocumentRecord(int id, String text, boolean deleted, String source, long importedAt,
                          Map<String, String> metadata) {
    }

    /** {@link #forEach} 的快照项。 */
    private record SnapshotEntry(int id, String text) {
    }

    /** 列表里的一项。 */
    public record DocumentView(int id, String text, String source, Map<String, String> metadata) {

        /** 兼容旧调用方：没有自定义元数据时 metadata 为空 Map。 */
        public DocumentView(int id, String text, String source) {
            this(id, text, source, Map.of());
        }
    }

    /**
     * 文档元数据。
     *
     * @param source     来源（上传时的文件名），空则记成 {@code 未标注}
     * @param importedAt 写入时间戳（毫秒），0 表示未知（老格式文件）
     */
    public record DocMeta(String source, long importedAt) {

        /** 来源未知时的占位值。过滤按来源圈候选集时，它也是一个合法来源。 */
        public static final String UNKNOWN_SOURCE = "未标注";

        public static DocMeta unknown() {
            return new DocMeta(UNKNOWN_SOURCE, 0L);
        }

        public static DocMeta of(String source, long importedAt) {
            String normalized = source == null || source.isBlank() ? UNKNOWN_SOURCE : source.trim();
            return new DocMeta(normalized, importedAt);
        }
    }

    /** 一页结果。 */
    public record Page(int total, int offset, int limit, List<DocumentView> items) {
    }
}
