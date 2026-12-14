package com.vectorsearch.api;

import com.vectorsearch.config.VectorSearchProperties;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayDeque;
import java.util.Deque;

/**
 * 管理密钥校验 —— 保护「能把东西弄没」的接口。
 *
 * <h2>为什么需要这一层</h2>
 * 这个项目带 {@code POST /api/admin/reset} 和 {@code DELETE /api/documents}，
 * 而 {@code docs/DEPLOY.md} 教的部署方式是「公网 IP + 8080 直接访问」。
 * 两者相加意味着：**任何人拿到地址就能清空知识库**。
 * 之前这个问题只是被写进文档当成已知风险，现在把它做成应用自带的能力。
 *
 * <h2>保护范围为什么只有两条规则</h2>
 * 只拦 <b>删除</b> 和 <b>管理</b>，不拦检索 / 统计 / 列表 / 上传。
 * 理由是这个项目要能当公开 demo 用：全都鉴权的话访客连搜都搜不了，
 * 而真正危险的是「能把东西弄没」的操作 —— 弄没之后没有撤销键。
 *
 * <h2>密钥为什么默认不启用</h2>
 * 留空 = 不鉴权，是本地开发的默认值。本地跑着玩还要先配个密钥是纯粹的摩擦，
 * 而且会让人为了省事去改代码。启动日志会明确告诉你当前处于哪种状态。
 */
@Component
public class ApiKeyFilter extends OncePerRequestFilter {

    /** 密钥请求头。用自定义头而不是 {@code Authorization}，避免和未来的标准认证方案抢同一个头。 */
    public static final String HEADER = "X-API-Key";

    private static final Logger log = LoggerFactory.getLogger(ApiKeyFilter.class);

    private final String apiKey;

    public ApiKeyFilter(VectorSearchProperties properties) {
        this.apiKey = properties.security().apiKey();
        if (apiKey.isEmpty()) {
            log.info("未配置管理密钥，删除与管理接口【不鉴权】。仅限本地开发 —— "
                    + "部署到公网前请设置环境变量 VECTOR_SEARCH_API_KEY");
        } else {
            log.info("已启用管理密钥：删除与管理接口需要 {} 请求头", HEADER);
        }
    }

    /** 密钥是否启用。没配就等于完全不干预请求。 */
    boolean enabled() {
        return !apiKey.isEmpty();
    }

    /**
     * 这个请求是否必须带密钥。
     *
     * <p>两条规则：<b>删除</b>（任何 {@code DELETE}）和<b>管理</b>（{@code /api/admin/**}）。
     * 其余一律放行。
     *
     * <p><b>路径必须先解码、归一化再判断</b>。直接看原始 URI 会被两种写法绕过：
     * {@code /api/%61dmin/reset}（百分号编码）和 {@code /api//admin/reset}
     * （重复斜杠）—— Spring MVC 的路由会解码并把它们映射到管理接口，
     * 而 {@code startsWith("/api/admin")} 看不出这是同一个路径。
     */
    static boolean requiresKey(String method, String path) {
        if (path == null) {
            return false;
        }
        // 删除无条件保护，与路径写法无关
        if ("DELETE".equalsIgnoreCase(method)) {
            return true;
        }
        String normalized = normalizePath(path);
        if (normalized == null) {
            return false;
        }
        return normalized.equalsIgnoreCase("/api/admin")
                || (normalized.length() > "/api/admin".length()
                    && normalized.regionMatches(true, 0, "/api/admin/", 0, "/api/admin/".length()));
    }

    /**
     * 把请求路径解码并归一化成<b>唯一</b>形式，供鉴权规则判断。
     *
     * <ul>
     *   <li>百分号解码 <b>两遍</b>：拦下 {@code %2561}（双重编码成 {@code %61}）</li>
     *   <li>反斜杠当分隔符、折叠重复斜杠、解析 {@code .} / {@code ..}</li>
     *   <li>去掉 {@code ;jsessionid=...} 这类路径参数</li>
     * </ul>
     *
     * <p>返回值以 {@code /} 开头、不含结尾斜杠；空路径返回 {@code "/"}。
     */
    static String normalizePath(String raw) {
        if (raw == null) {
            return null;
        }
        String path = raw;
        int query = path.indexOf('?');
        if (query >= 0) {
            path = path.substring(0, query);
        }
        int fragment = path.indexOf('#');
        if (fragment >= 0) {
            path = path.substring(0, fragment);
        }
        // 两遍解码：%2561 -> %61 -> a
        path = percentDecode(percentDecode(path));

        Deque<String> segments = new ArrayDeque<>();
        for (String segment : path.split("[/\\\\]+")) {
            int parameter = segment.indexOf(';');
            if (parameter >= 0) {
                segment = segment.substring(0, parameter);
            }
            if (segment.isEmpty() || ".".equals(segment)) {
                continue;
            }
            if ("..".equals(segment)) {
                // 越过根目录的 .. 直接忽略，保持结果为绝对路径
                if (!segments.isEmpty()) {
                    segments.removeLast();
                }
                continue;
            }
            segments.addLast(segment);
        }

        if (segments.isEmpty()) {
            return "/";
        }
        StringBuilder normalized = new StringBuilder(path.length() + 2);
        for (String segment : segments) {
            normalized.append('/').append(segment);
        }
        return normalized.toString();
    }

    /**
     * 一次 UTF-8 百分号解码。非法的 {@code %} 序列原样保留，不抛异常 ——
     * 鉴权层不能因为畸形输入把请求变成 500（那本身也是一种信息泄漏）。
     */
    private static String percentDecode(String value) {
        if (value.indexOf('%') < 0) {
            return value;
        }
        ByteArrayOutputStream bytes = new ByteArrayOutputStream(value.length());
        int i = 0;
        while (i < value.length()) {
            char c = value.charAt(i);
            if (c == '%' && i + 2 < value.length()) {
                int high = Character.digit(value.charAt(i + 1), 16);
                int low = Character.digit(value.charAt(i + 2), 16);
                if (high >= 0 && low >= 0) {
                    bytes.write((high << 4) + low);
                    i += 3;
                    continue;
                }
            }
            // 普通字符按 UTF-8 编码写入，保证混排的中文路径也能正确解码
            byte[] encoded = String.valueOf(c).getBytes(StandardCharsets.UTF_8);
            bytes.write(encoded, 0, encoded.length);
            i++;
        }
        return bytes.toString(StandardCharsets.UTF_8);
    }

    /**
     * 常数时间比较。
     *
     * <p>{@code equals} 会在第一个不同字节处返回，比较耗时可被用来逐字节猜出密钥。
     * 演示项目也照这个写 —— 这才是「知道自己在做什么」，而不是等上线了再补。
     */
    private boolean matches(String provided) {
        if (provided == null) {
            return false;
        }
        return MessageDigest.isEqual(
                provided.getBytes(StandardCharsets.UTF_8),
                apiKey.getBytes(StandardCharsets.UTF_8));
    }

    @Override
    protected void doFilterInternal(HttpServletRequest request, HttpServletResponse response,
                                    FilterChain chain) throws ServletException, IOException {
        // 同时看原始 requestURI 与容器已解码的 servletPath：
        // 任何一个归一化后命中受保护路径就必须带密钥，避免不同容器解码时机差异造成绕过
        boolean needsKey = requiresKey(request.getMethod(), request.getRequestURI())
                || requiresKey(request.getMethod(), request.getServletPath());
        if (!enabled() || !needsKey) {
            chain.doFilter(request, response);
            return;
        }
        if (matches(request.getHeader(HEADER))) {
            chain.doFilter(request, response);
            return;
        }

        log.warn("拒绝未授权请求: {} {}（缺少或错误的 {}）",
                request.getMethod(), request.getRequestURI(), HEADER);
        response.setStatus(HttpServletResponse.SC_UNAUTHORIZED);
        response.setContentType("application/json;charset=UTF-8");
        response.getWriter().write("{\"error\":\"unauthorized\","
                + "\"message\":\"该操作需要管理密钥，请在请求头 " + HEADER + " 中提供\"}");
    }
}
