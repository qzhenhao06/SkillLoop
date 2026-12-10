-- Run this migration once after confirming the question_bank table exists.
-- It removes only the obsolete reviewed column; question rows are preserved.
ALTER TABLE question_bank
    DROP COLUMN reviewed;
