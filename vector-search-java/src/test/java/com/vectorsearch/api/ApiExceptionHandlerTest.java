package com.vectorsearch.api;

import com.vectorsearch.client.ModelServiceClient;
import com.vectorsearch.service.DocumentStore;
import com.vectorsearch.service.IndexMaintenanceService;
import com.vectorsearch.service.SearchService;
import com.vectorsearch.service.SparseIndexManager;
import com.vectorsearch.service.VectorIndexManager;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.http.ProblemDetail;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.multipart.MaxUploadSizeExceededException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.mockito.Mockito.mock;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * 校验与错误响应的回归测试。
 *
 * <p>这组测试要钉住三件事：
 * <ol>
 *   <li>{@code @Valid} 失败返回 400，且响应体里有字段级错误（前端能指出哪一项不对）；</li>
 *   <li>批量上限 1000 与单条 text 上限 50000 真的生效（否则一次请求就能把模型服务打超时）；</li>
 *   <li>文件过大是 413、非法状态是 409，而不是混成 500。</li>
 * </ol>
 */
class ApiExceptionHandlerTest {

    private MockMvc mvc;

    @BeforeEach
    void setUp() {
        SearchService searchService = mock(SearchService.class);
        VectorIndexManager indexManager = mock(VectorIndexManager.class);
        SparseIndexManager sparseIndexManager = mock(SparseIndexManager.class);
        DocumentStore documentStore = mock(DocumentStore.class);
        ModelServiceClient modelServiceClient = mock(ModelServiceClient.class);
        IndexMaintenanceService maintenance = mock(IndexMaintenanceService.class);

        mvc = MockMvcBuilders.standaloneSetup(new SearchController(
                        searchService, indexManager, sparseIndexManager,
                        documentStore, modelServiceClient, maintenance))
                .setControllerAdvice(new ApiExceptionHandler())
                .build();
    }

    @Test
    @DisplayName("空 query -> 400，响应体带字段级错误")
    void blankQueryReturns400() throws Exception {
        mvc.perform(post("/api/search")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"query\":\"   \"}"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.title").value("请求参数校验失败"))
                .andExpect(jsonPath("$.errors[0].field").value("query"));
    }

    @Test
    @DisplayName("documents 为空 -> 400")
    void emptyBatchReturns400() throws Exception {
        mvc.perform(post("/api/documents")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"documents\":[]}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    @DisplayName("批量超过 1000 条 -> 400")
    void oversizedBatchReturns400() throws Exception {
        StringBuilder body = new StringBuilder("{\"documents\":[");
        for (int i = 0; i <= 1000; i++) {
            if (i > 0) {
                body.append(',');
            }
            body.append("{\"id\":").append(i).append(",\"text\":\"x\"}");
        }
        body.append("]}");

        mvc.perform(post("/api/documents")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body.toString()))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.title").value("请求参数校验失败"));
    }

    @Test
    @DisplayName("单条 text 超过 50000 字符 -> 400")
    void oversizedTextReturns400() throws Exception {
        String text = "a".repeat(50_001);
        String body = "{\"documents\":[{\"id\":1,\"text\":\"" + text + "\"}]}";

        mvc.perform(post("/api/documents")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body))
                .andExpect(status().isBadRequest());
    }

    @Test
    @DisplayName("IllegalStateException -> 409，而不是 500")
    void illegalStateMapsTo409() {
        ApiExceptionHandler handler = new ApiExceptionHandler();

        ProblemDetail problem = handler.handleIllegalState(
                new IllegalStateException("只有 HNSW 索引支持快照"));

        assertEquals(409, problem.getStatus());
        assertEquals("当前状态不允许该操作", problem.getTitle());
        assertNotNull(problem.getDetail());
    }

    @Test
    @DisplayName("上传超限 -> 413")
    void uploadTooLargeMapsTo413() {
        ApiExceptionHandler handler = new ApiExceptionHandler();

        ProblemDetail problem = handler.handleUploadTooLarge(
                new MaxUploadSizeExceededException(20L * 1024 * 1024));

        assertEquals(413, problem.getStatus());
        assertEquals("文件过大", problem.getTitle());
    }
}
