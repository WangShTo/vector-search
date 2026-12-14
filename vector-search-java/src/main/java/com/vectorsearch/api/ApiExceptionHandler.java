package com.vectorsearch.api;

import com.vectorsearch.client.ModelServiceException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.validation.FieldError;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.multipart.MaxUploadSizeExceededException;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 统一异常处理。
 *
 * <p>用 Spring 6 的 {@link ProblemDetail}（RFC 7807），返回结构化错误
 * 而不是默认的 Whitelabel 页面 —— 压测脚本要能区分「服务挂了」和
 * 「参数传错了」，否则失败原因全靠猜。
 */
@RestControllerAdvice
public class ApiExceptionHandler {

    private static final Logger log = LoggerFactory.getLogger(ApiExceptionHandler.class);

    /**
     * 模型服务不可用 → 503。
     *
     * <p>单独处理而不是混进 500：这是<b>外部依赖故障</b>，
     * 调用方重试可能就好了，和代码 bug 是不同的语义。
     */
    @ExceptionHandler(ModelServiceException.class)
    public ProblemDetail handleModelService(ModelServiceException e) {
        log.error("模型服务调用失败 (status={}): {}", e.statusCode(), e.getMessage());
        ProblemDetail problem = ProblemDetail.forStatusAndDetail(
                HttpStatus.SERVICE_UNAVAILABLE,
                "向量模型服务不可用：" + e.getMessage());
        problem.setTitle("模型服务异常");
        problem.setProperty("statusCode", e.statusCode());
        return problem;
    }

    /** 参数问题 → 400。 */
    @ExceptionHandler(IllegalArgumentException.class)
    public ProblemDetail handleIllegalArgument(IllegalArgumentException e) {
        log.warn("非法请求参数: {}", e.getMessage());
        ProblemDetail problem = ProblemDetail.forStatusAndDetail(
                HttpStatus.BAD_REQUEST, e.getMessage());
        problem.setTitle("请求参数错误");
        return problem;
    }

    /**
     * Bean Validation 失败 → 400。
     *
     * <p>Spring 默认会返回 400，但响应体是 whitelabel/框架默认结构，
     * 前端拿不到「到底哪个字段不对」。这里把字段级错误整理成
     * {@code errors: [{field, message}]}，和 {@link ProblemDetail} 兼容。
     */
    @ExceptionHandler(MethodArgumentNotValidException.class)
    public ProblemDetail handleValidation(MethodArgumentNotValidException e) {
        List<Map<String, String>> errors = new ArrayList<>();
        for (FieldError error : e.getBindingResult().getFieldErrors()) {
            Map<String, String> item = new LinkedHashMap<>();
            item.put("field", error.getField());
            item.put("message", error.getDefaultMessage());
            errors.add(item);
        }
        // 对象级约束（例如 List 元素上的 @NotNull）没有 field，单独收集
        e.getBindingResult().getGlobalErrors().forEach(error -> {
            Map<String, String> item = new LinkedHashMap<>();
            item.put("field", error.getObjectName());
            item.put("message", error.getDefaultMessage());
            errors.add(item);
        });
        String detail = errors.isEmpty()
                ? "请求参数校验失败"
                : errors.get(0).get("field") + " " + errors.get(0).get("message");
        log.warn("请求参数校验失败: {}", detail);

        ProblemDetail problem = ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST, detail);
        problem.setTitle("请求参数校验失败");
        problem.setProperty("errors", errors);
        return problem;
    }

    /** 上传文件超过 spring.servlet.multipart 限制 → 413（不是 400：语义是「载荷太大」）。 */
    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ProblemDetail handleUploadTooLarge(MaxUploadSizeExceededException e) {
        log.warn("上传文件超过大小限制: {}", e.getMessage());
        ProblemDetail problem = ProblemDetail.forStatusAndDetail(
                HttpStatus.PAYLOAD_TOO_LARGE,
                "上传文件超过大小限制，请拆分后重试");
        problem.setTitle("文件过大");
        return problem;
    }

    /**
     * 非法状态 → 409。
     *
     * <p>典型场景：对 brute-force 索引调快照、落盘时磁盘失败、在不可重入的状态下
     * 做维护操作。这些不是「参数写错」（400），也不是「代码崩了」（500），
     * 而是「当前状态不允许这个操作」—— 用 409 让调用方能区分并重试。
     */
    @ExceptionHandler(IllegalStateException.class)
    public ProblemDetail handleIllegalState(IllegalStateException e) {
        log.warn("非法状态: {}", e.getMessage());
        ProblemDetail problem = ProblemDetail.forStatusAndDetail(
                HttpStatus.CONFLICT, e.getMessage());
        problem.setTitle("当前状态不允许该操作");
        return problem;
    }
}
