-- 第一次导入时建立独立项目库；若数据库名不同，可在 .env 中同步修改。
CREATE DATABASE IF NOT EXISTS skillloop_tutor
    CHARACTER SET utf8mb4;

USE skillloop_tutor;

CREATE TABLE IF NOT EXISTS question_bank (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    question_key VARCHAR(64) NOT NULL COMMENT '导入键，避免重复插入同一题',
    subject VARCHAR(80) NOT NULL COMMENT '知识主题，如 LangGraph',
    difficulty VARCHAR(10) NOT NULL COMMENT '难度标记，如 A',
    question_type VARCHAR(30) NOT NULL DEFAULT '简答',
    question_text TEXT NOT NULL COMMENT '题目',
    reference_answer MEDIUMTEXT NOT NULL COMMENT '参考答案',
    rubric_json JSON NOT NULL COMMENT '评分点及各点满分',
    source VARCHAR(500) NULL COMMENT '资料来源，可暂时为空',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_question_key (question_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 题目内容对应 data/question_seed.md。
-- 使用 question_key + ON DUPLICATE KEY UPDATE，重复运行本文件不会重复增加这三题。
INSERT INTO question_bank (
    question_key, subject, difficulty, question_type,
    question_text, reference_answer, rubric_json, source
) VALUES
(
    'lg_state_node_edge', 'LangGraph', 'A', '简答',
    'State、Node、Edge 在 LangGraph 中分别负责什么？',
    'State 保存流程共享的数据；Node 读取状态并执行处理；Edge 决定节点之间的流转。',
    '[{"key":"说明 State 的作用","max_score":30},{"key":"说明 Node 的作用","max_score":30},{"key":"说明 Edge 的作用","max_score":30},{"key":"能说明它们如何配合","max_score":10}]',
    NULL
),
(
    'lc_prompt_template_chat_model', 'LangChain', 'A', '简答',
    '在 LangChain 中，PromptTemplate 和 ChatModel 分别起什么作用？它们是如何配合工作的？',
    'PromptTemplate 负责构建和管理提示词模板，将用户输入动态填充进预设格式中；ChatModel 负责接收组装好的提示词，调用底层大模型并返回 AI 回复。配合过程：用户数据填入 Template 生成最终 Prompt，再将 Prompt 传入 Model 获取结果。',
    '[{"key":"说明 PromptTemplate 的作用","max_score":30},{"key":"说明 ChatModel 的作用","max_score":30},{"key":"描述二者配合的工作流","max_score":30},{"key":"回答条理清晰、表达准确","max_score":10}]',
    NULL
),
(
    'fastapi_get_async', 'FastAPI', 'A', '简答',
    'FastAPI 中的 @app.get 装饰器和 async def 分别代表什么含义？为什么在处理大模型请求时推荐使用 async？',
    '@app.get 定义了处理 HTTP GET 请求的路由；async def 声明了一个异步函数。在处理大模型请求时推荐使用 async，是因为大模型生成回复耗时较长，属于 I/O 密集型操作，使用异步可以在等待模型返回期间让出 CPU 去处理其他用户的请求，避免主线程阻塞，从而提高系统的并发能力。',
    '[{"key":"解释 @app.get 的作用","max_score":30},{"key":"解释 async def 的作用","max_score":20},{"key":"说明为什么调用大模型要用 async","max_score":40},{"key":"回答逻辑清晰、表达准确","max_score":10}]',
    NULL
)
ON DUPLICATE KEY UPDATE
    subject = VALUES(subject),
    difficulty = VALUES(difficulty),
    question_type = VALUES(question_type),
    question_text = VALUES(question_text),
    reference_answer = VALUES(reference_answer),
    rubric_json = VALUES(rubric_json),
    source = VALUES(source);

-- 每次评分后保存一条答题记录，供后续复习和薄弱点统计使用。
CREATE TABLE IF NOT EXISTS practice_record (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    user_id VARCHAR(64) NOT NULL DEFAULT 'local_user' COMMENT '当前 Demo 用户；接入登录后由后端提供',
    thread_id VARCHAR(100) NOT NULL COMMENT 'LangGraph 会话标识',
    round_id VARCHAR(36) NULL COMMENT '一次训练轮次编号；用于区分同一会话中的多轮训练',
    question_id BIGINT UNSIGNED NOT NULL COMMENT '对应 question_bank.id',
    subject VARCHAR(80) NOT NULL COMMENT '知识主题',
    difficulty VARCHAR(10) NOT NULL COMMENT '题目难度',
    question_text TEXT NOT NULL COMMENT '题目快照',
    user_answer MEDIUMTEXT NOT NULL COMMENT '用户提交的答案',
    base_score INT NOT NULL COMMENT 'Qwen 评分后的基础分',
    max_score INT NOT NULL COMMENT '本题满分，统一为 100',
    hint_level TINYINT UNSIGNED NOT NULL DEFAULT 0 COMMENT '本题使用过的最高提示级别',
    hint_deduction INT UNSIGNED NOT NULL DEFAULT 0 COMMENT '提示扣分',
    final_score INT UNSIGNED NOT NULL DEFAULT 0 COMMENT '扣除提示分后的最终分',
    evaluation_items JSON NOT NULL COMMENT '逐评分点结果',
    evaluation_feedback TEXT NULL COMMENT '本题整体反馈',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_user_created (user_id, created_at),
    KEY idx_thread_created (thread_id, created_at),
    KEY idx_thread_round_created (thread_id, round_id, created_at),
    KEY idx_subject_created (subject, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
