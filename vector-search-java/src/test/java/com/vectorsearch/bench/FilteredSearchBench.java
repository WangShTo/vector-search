package com.vectorsearch.bench;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.vectorsearch.core.SearchResult;
import com.vectorsearch.core.hnsw.HnswIndex;
import com.vectorsearch.core.hnsw.HnswParams;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntPredicate;

/**
 * 过滤检索三种策略的对照实验。
 *
 * <pre>
 *   post-filter   先不过滤召回 topN，再在结果上筛（老实现，低选择性下 recall 崩）
 *   pushdown      HNSW 遍历时把谓词下推，ef 按选择性放大
 *   adaptive      pushdown + 低选择性时改走 exactFilteredSearch（SIMD 全表线性扫描）
 * </pre>
 *
 * <p>输出 {@code bench/results/filtered-search.json}，供报告脚本读取。
 * 不在 mvn test 里运行：50k×512 建图要几十秒，属于 Wave 3A 的基准任务。
 *
 * <p>运行：
 * <pre>
 *   java -Dbench.n=50000 -Dbench.dim=512 -cp ... com.vectorsearch.bench.FilteredSearchBench
 * </pre>
 */
public final class FilteredSearchBench {

    private static final ObjectMapper MAPPER = new ObjectMapper()
            .enable(SerializationFeature.INDENT_OUTPUT);

    private FilteredSearchBench() {
    }

    public static void main(String[] args) throws Exception {
        int nodeCount = Integer.getInteger("bench.n", 50_000);
        int dimension = Integer.getInteger("bench.dim", 512);
        int topK = Integer.getInteger("bench.topK", 10);
        int efSearch = Integer.getInteger("bench.efSearch", 100);
        int queryCount = Integer.getInteger("bench.queries", 20);
        int rounds = Integer.getInteger("bench.rounds", 60);
        int m = Integer.getInteger("bench.m", 16);
        int efConstruction = Integer.getInteger("bench.efConstruction", 200);
        double linearThreshold = Double.parseDouble(
                System.getProperty("bench.linearSelectivity", "0.05"));
        int linearMaxDocs = Integer.getInteger("bench.linearMaxDocs", 2000);
        String out = System.getProperty("bench.out", "bench/results/filtered-search.json");

        System.out.printf("过滤检索对照 n=%d dim=%d topK=%d ef=%d queries=%d%n",
                nodeCount, dimension, topK, efSearch, queryCount);

        SyntheticDataset.Dataset dataset = SyntheticDataset.clustered(
                nodeCount, dimension, queryCount,
                SyntheticDataset.recommendedClusters(nodeCount), 42L);

        HnswIndex index = new HnswIndex(dimension, HnswParams.of(m, efConstruction), 42L);
        long buildStart = System.nanoTime();
        for (int id = 0; id < dataset.size(); id++) {
            index.add(id, dataset.vectors()[id]);
        }
        long buildMillis = (System.nanoTime() - buildStart) / 1_000_000L;
        System.out.printf("建图完成: %d ms%n", buildMillis);

        // 统一 JIT 预热三条路径，避免第一档 0.5% 选择率背上冷编译成本
        IntPredicate warmupFilter = id -> Math.floorMod(id, 100) < 5;
        for (int w = 0; w < 60; w++) {
            float[] wq = dataset.queries()[w % queryCount];
            index.search(wq, topK, efSearch);
            index.search(wq, topK, efSearch, warmupFilter);
            index.exactFilteredSearch(wq, topK, warmupFilter);
        }

        double[] selectivities = {0.005, 0.01, 0.05, 0.2, 0.5};
        List<Map<String, Object>> rows = new ArrayList<>();
        for (double requested : selectivities) {
            int cutoff = Math.max(1, (int) Math.round(requested * 1000));
            IntPredicate filter = id -> Math.floorMod(id, 1000) < cutoff;
            int matching = 0;
            for (int id = 0; id < dataset.size(); id++) {
                if (filter.test(id)) {
                    matching++;
                }
            }
            double actualSelectivity = (double) matching / dataset.size();

            List<List<SearchResult>> truth = new ArrayList<>(queryCount);
            for (int q = 0; q < queryCount; q++) {
                truth.add(index.exactFilteredSearch(dataset.queries()[q], topK, filter));
            }

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("requestedSelectivity", requested);
            row.put("actualSelectivity", round(actualSelectivity));
            row.put("matchingDocs", matching);
            row.put("topK", topK);
            row.put("postFilter", measure(index, dataset, truth, filter, topK,
                    efSearch, rounds, Strategy.POST_FILTER, linearThreshold, linearMaxDocs, matching));
            row.put("pushdown", measure(index, dataset, truth, filter, topK,
                    efSearch, rounds, Strategy.PUSHDOWN, linearThreshold, linearMaxDocs, matching));
            row.put("adaptive", measure(index, dataset, truth, filter, topK,
                    efSearch, rounds, Strategy.ADAPTIVE, linearThreshold, linearMaxDocs, matching));
            rows.add(row);
            System.out.printf("  选择率 %.2f%% -> %.4f%%（%d 篇）完成%n",
                    requested * 100, actualSelectivity * 100, matching);
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("nodeCount", nodeCount);
        result.put("dimension", dimension);
        result.put("topK", topK);
        result.put("efSearch", efSearch);
        result.put("queries", queryCount);
        result.put("buildMillis", buildMillis);
        result.put("linearScanSelectivity", linearThreshold);
        result.put("linearScanMaxDocs", linearMaxDocs);
        result.put("rows", rows);

        Path path = Path.of(out);
        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        MAPPER.writeValue(path.toFile(), result);
        System.out.println("结果已写入: " + path.toAbsolutePath());
    }

    private enum Strategy {
        POST_FILTER, PUSHDOWN, ADAPTIVE
    }

    private static Map<String, Object> measure(HnswIndex index, SyntheticDataset.Dataset dataset,
                                               List<List<SearchResult>> truth,
                                               IntPredicate filter, int topK, int efSearch,
                                               int rounds, Strategy strategy,
                                               double linearThreshold, int linearMaxDocs,
                                               int matching) {
        int queryCount = truth.size();
        long[] samples = new long[rounds];
        int hits = 0;
        int total = 0;

        for (int q = 0; q < queryCount; q++) {
            runOne(index, dataset.queries()[q], filter, topK, efSearch, strategy,
                    linearThreshold, linearMaxDocs, matching);
        }
        for (int r = 0; r < rounds; r++) {
            float[] query = dataset.queries()[r % queryCount];
            long start = System.nanoTime();
            List<SearchResult> actual = runOne(index, query, filter, topK, efSearch,
                    strategy, linearThreshold, linearMaxDocs, matching);
            samples[r] = System.nanoTime() - start;
            Set<Integer> actualIds = ids(actual);
            for (SearchResult expected : truth.get(r % queryCount)) {
                total++;
                if (actualIds.contains(expected.id())) {
                    hits++;
                }
            }
        }
        java.util.Arrays.sort(samples);
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("recall", total == 0 ? 0.0 : round((double) hits / total));
        row.put("p50Micros", round(samples[samples.length / 2] / 1000.0));
        row.put("p95Micros", round(samples[(int) (samples.length * 0.95)] / 1000.0));
        row.put("p99Micros", round(samples[(int) (samples.length * 0.99)] / 1000.0));
        return row;
    }

    private static List<SearchResult> runOne(HnswIndex index, float[] query,
                                             IntPredicate filter, int topK, int efSearch,
                                             Strategy strategy,
                                             double linearThreshold, int linearMaxDocs,
                                             int matching) {
        return switch (strategy) {
            case POST_FILTER -> {
                List<SearchResult> raw = index.search(query, Math.max(topK * 4, 50), efSearch);
                List<SearchResult> filtered = new ArrayList<>(topK);
                for (SearchResult hit : raw) {
                    if (filter.test(hit.id())) {
                        filtered.add(hit);
                        if (filtered.size() >= topK) {
                            break;
                        }
                    }
                }
                yield filtered;
            }
            case PUSHDOWN -> index.search(query, topK, efSearch, filter);
            case ADAPTIVE -> {
                boolean exact = matching <= linearMaxDocs
                        || (double) matching / Math.max(1, index.size()) <= linearThreshold;
                yield exact
                        ? index.exactFilteredSearch(query, topK, filter)
                        : index.search(query, topK, efSearch, filter);
            }
        };
    }

    private static Set<Integer> ids(List<SearchResult> results) {
        Set<Integer> ids = new HashSet<>();
        for (SearchResult result : results) {
            ids.add(result.id());
        }
        return ids;
    }

    private static double round(double value) {
        return Math.round(value * 10_000.0) / 10_000.0;
    }
}
