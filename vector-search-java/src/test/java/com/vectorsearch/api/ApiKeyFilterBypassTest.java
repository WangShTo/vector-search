package com.vectorsearch.api;

import com.vectorsearch.config.VectorSearchProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockFilterChain;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.mock.web.MockHttpServletResponse;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * 管理路径的编码/归一化绕过测试。
 *
 * <p>Spring MVC 在路由前会解码并归一化路径：{@code /api/%61dmin/reset}
 * 与 {@code /api//admin/reset} 最终都会进 {@code /api/admin/reset}。
 * 如果过滤器直接拿原始 requestURI 做 {@code startsWith("/api/admin")}，
 * 上面两种写法都能绕过 X-API-Key 直接清空知识库。
 */
class ApiKeyFilterBypassTest {

    private static final String KEY = "s3cret";

    private static VectorSearchProperties props() {
        return new VectorSearchProperties(
                null, 0, null, null, new VectorSearchProperties.Security(KEY), null);
    }

    private static MockHttpServletResponse run(ApiKeyFilter filter, String method,
                                               String path, String providedKey) throws Exception {
        MockHttpServletRequest request = new MockHttpServletRequest(method, path);
        request.setServletPath(path);
        if (providedKey != null) {
            request.addHeader(ApiKeyFilter.HEADER, providedKey);
        }
        MockHttpServletResponse response = new MockHttpServletResponse();
        filter.doFilter(request, response, new MockFilterChain());
        return response;
    }

    @Test
    @DisplayName("百分号编码的 /api/%61dmin 不能绕过鉴权")
    void percentEncodedAdminRejected() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        assertEquals(401, run(filter, "POST", "/api/%61dmin/reset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/%61dmin/snapshot", null).getStatus());
    }

    @Test
    @DisplayName("双重编码的 /api/%2561dmin 也不能绕过")
    void doubleEncodedAdminRejected() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        assertEquals(401, run(filter, "POST", "/api/%2561dmin/reset", null).getStatus());
    }

    @Test
    @DisplayName("重复斜杠与 . / .. 归一化后仍是管理路径")
    void normalizedSegmentsRejected() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        assertEquals(401, run(filter, "POST", "/api//admin/reset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/./admin/reset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/foo/../admin/reset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/%2e%2e/api/admin/reset", null).getStatus());
    }

    @Test
    @DisplayName("编码的斜杠与路径参数不能绕过")
    void encodedSlashAndPathParametersRejected() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        assertEquals(401, run(filter, "POST", "/api/admin%2Freset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/admin;jsessionid=abc/reset", null).getStatus());
        assertEquals(401, run(filter, "POST", "/api/ADMIN/reset", null).getStatus());
    }

    @Test
    @DisplayName("带正确密钥时，编码路径照常放行")
    void encodedPathWithCorrectKeyPasses() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        MockHttpServletRequest request =
                new MockHttpServletRequest("POST", "/api/%61dmin/reset");
        request.setServletPath("/api/%61dmin/reset");
        request.addHeader(ApiKeyFilter.HEADER, KEY);
        MockHttpServletResponse response = new MockHttpServletResponse();
        MockFilterChain chain = new MockFilterChain();
        filter.doFilter(request, response, chain);

        assertEquals(200, response.getStatus());
        assertNotNull(chain.getRequest(), "密钥正确时必须继续往下走");
    }

    @Test
    @DisplayName("前缀相似但非管理接口的路径不误伤")
    void similarPrefixIsNotProtected() throws Exception {
        ApiKeyFilter filter = new ApiKeyFilter(props());

        assertEquals(200, run(filter, "POST", "/api/administrator", null).getStatus());
        assertEquals(200, run(filter, "GET", "/api/admin-ish/stats", null).getStatus());
    }

    @Test
    @DisplayName("normalizePath 的纯函数行为")
    void normalizePathRules() {
        assertEquals("/api/admin/reset",
                ApiKeyFilter.normalizePath("/api/%61dmin/reset"));
        assertEquals("/api/admin/reset",
                ApiKeyFilter.normalizePath("/api//admin/./reset"));
        assertEquals("/api/admin/reset",
                ApiKeyFilter.normalizePath("/api/foo/../admin/reset"));
        assertEquals("/api/admin/reset",
                ApiKeyFilter.normalizePath("/api/%2561dmin/reset"));
        assertEquals("/", ApiKeyFilter.normalizePath(""));
        assertNull(ApiKeyFilter.normalizePath(null));
    }

    @Test
    @DisplayName("规则判定对归一化路径生效")
    void requiresKeyUsesNormalizedPath() {
        assertFalse(ApiKeyFilter.requiresKey("POST", "/api/administrator"));
        org.junit.jupiter.api.Assertions.assertTrue(
                ApiKeyFilter.requiresKey("POST", "/api//admin/reset"));
        org.junit.jupiter.api.Assertions.assertTrue(
                ApiKeyFilter.requiresKey("POST", "/api/%61dmin/reset"));
    }
}
