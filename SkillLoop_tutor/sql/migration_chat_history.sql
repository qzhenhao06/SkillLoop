-- 历史会话列表和用户可见消息；LangGraph State 保存在单独的 SQLite Checkpointer 文件。
CREATE TABLE IF NOT EXISTS conversations (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    thread_id VARCHAR(100) NOT NULL COMMENT 'LangGraph 会话编号',
    owner_email VARCHAR(254) NOT NULL COMMENT 'JWT 验证后的会话归属邮箱',
    title VARCHAR(120) NOT NULL DEFAULT '新会话' COMMENT '首条用户消息截断后的会话标题',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_conversations_thread_id (thread_id),
    KEY idx_conversations_owner_updated (owner_email, updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    thread_id VARCHAR(100) NOT NULL COMMENT '关联 conversations.thread_id',
    role ENUM('user', 'assistant') NOT NULL COMMENT '用户或助手角色',
    content MEDIUMTEXT NOT NULL COMMENT '实际展示给用户的纯文本消息',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_chat_messages_thread_id_id (thread_id, id),
    CONSTRAINT fk_chat_messages_conversation
        FOREIGN KEY (thread_id)
        REFERENCES conversations (thread_id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
