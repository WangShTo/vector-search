package com.vectorsearch.core.hnsw;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** {@link HnswIndex.IntFloatHeap} 的堆序 / tie-break / 扩容测试。 */
class IntFloatHeapTest {

    @Test
    @DisplayName("max 堆按分数降序、同分 id 升序弹出")
    void maxHeapOrder() {
        HnswIndex.IntFloatHeap heap = new HnswIndex.IntFloatHeap(true, 2);
        heap.push(5, 0.5f);
        heap.push(2, 0.9f);
        heap.push(7, 0.5f);

        assertEquals(2, heap.peekId());
        assertEquals(2, heap.popId());
        assertEquals(5, heap.popId());
        assertEquals(7, heap.popId());
        assertTrue(heap.isEmpty());
    }

    @Test
    @DisplayName("min 堆按分数升序、同分 id 降序弹出（根是最差）")
    void minHeapOrder() {
        HnswIndex.IntFloatHeap heap = new HnswIndex.IntFloatHeap(false, 2);
        heap.push(5, 0.5f);
        heap.push(2, 0.9f);
        heap.push(7, 0.5f);

        // 同分时 id 大的更差，应在堆顶
        assertEquals(7, heap.peekId());
        assertEquals(7, heap.popId());
        assertEquals(5, heap.popId());
        assertEquals(2, heap.popId());
    }

    @Test
    @DisplayName("replaceTop 重新下滤，betterThanTop 与堆序一致")
    void replaceTopAndBetterThanTop() {
        HnswIndex.IntFloatHeap heap = new HnswIndex.IntFloatHeap(false, 4);
        heap.push(1, 0.1f);
        heap.push(2, 0.2f);
        heap.push(3, 0.3f);
        assertEquals(1, heap.peekId());
        assertTrue(heap.betterThanTop(9, 0.9f));
        assertFalse(heap.betterThanTop(9, 0.05f));

        heap.replaceTop(9, 0.9f);
        // 小顶堆的根仍然是最差：0.9 换掉 0.1 之后，2(0.2) 成为新的根
        assertEquals(2, heap.peekId());
        assertEquals(2, heap.popId());
        assertEquals(3, heap.popId());
        assertEquals(9, heap.popId());
    }

    @Test
    @DisplayName("push 超过初始容量时动态扩容，不丢元素")
    void growsBeyondInitialCapacity() {
        HnswIndex.IntFloatHeap heap = new HnswIndex.IntFloatHeap(true, 2);
        for (int i = 0; i < 1000; i++) {
            heap.push(i, i);
        }
        assertEquals(1000, heap.size());
        for (int i = 999; i >= 0; i--) {
            assertEquals(i, heap.peekId());
            assertEquals(i, heap.popId());
        }
    }

    @Test
    @DisplayName("popInto 把 min 堆从差到好写进指定下标")
    void popIntoWritesRequestedIndex() {
        HnswIndex.IntFloatHeap heap = new HnswIndex.IntFloatHeap(false, 4);
        heap.push(1, 0.1f);
        heap.push(2, 0.2f);
        heap.push(3, 0.3f);

        int[] ids = new int[3];
        float[] scores = new float[3];
        for (int i = 2; i >= 0; i--) {
            heap.popInto(ids, scores, i);
        }

        assertEquals(3, ids[0]);
        assertEquals(2, ids[1]);
        assertEquals(1, ids[2]);
        assertEquals(0.3f, scores[0]);
    }
}
