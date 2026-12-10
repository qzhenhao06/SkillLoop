-- 在现有 skillloop_tutor 数据库中执行一次，不会删除已有答题记录。
USE skillloop_tutor;

ALTER TABLE practice_record
    ADD COLUMN hint_level TINYINT UNSIGNED NOT NULL DEFAULT 0
        COMMENT '本题使用过的最高提示级别' AFTER max_score,
    ADD COLUMN hint_deduction INT UNSIGNED NOT NULL DEFAULT 0
        COMMENT '提示扣分' AFTER hint_level,
    ADD COLUMN final_score INT UNSIGNED NULL
        COMMENT '扣除提示分后的最终分' AFTER hint_deduction;

-- 旧记录没有提示扣分，按原基础分填入最终分，保留历史成绩。
UPDATE practice_record
SET final_score = GREATEST(0, base_score - hint_deduction)
WHERE final_score IS NULL;

ALTER TABLE practice_record
    MODIFY COLUMN final_score INT UNSIGNED NOT NULL DEFAULT 0
        COMMENT '扣除提示分后的最终分';
