-- 在现有 skillloop_tutor 数据库中执行一次，不会删除或改写已有答题记录。
USE skillloop_tutor;

-- 将来的评分记录通过 round_id 标明属于哪一轮训练；旧记录保持 NULL。
ALTER TABLE practice_record
    ADD COLUMN round_id VARCHAR(36) NULL
        COMMENT '一次训练轮次编号；用于区分同一会话中的多轮训练' AFTER thread_id,
    ADD KEY idx_thread_round_created (thread_id, round_id, created_at);
