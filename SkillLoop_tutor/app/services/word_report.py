"""按一轮完整训练生成 Word 复盘报告。"""

from pathlib import Path
from uuid import UUID

from app.db.practice_record import get_latest_complete_round_records
from app.practice.nodes.progress import _build_weak_points
from app.practice.nodes.review import review_node


PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]
REPORT_DIRECTORY = PROJECT_DIRECTORY / "data" / "reports"


def get_report_file_path(thread_id: str, round_id: str) -> Path:
    """用合法 UUID 组成报告文件路径，避免用户传入任意文件路径。"""

    safe_thread_id = str(UUID(thread_id))
    safe_round_id = str(UUID(round_id))
    return REPORT_DIRECTORY / f"{safe_thread_id}_{safe_round_id}.docx"


def _format_time(value) -> str:
    """把数据库时间格式化为报告中可读的日期时间。"""

    if value is None:
        return "未知"
    return value.strftime("%Y-%m-%d %H:%M")


def _build_report_data(records: list[dict], target_count: int) -> dict:
    """根据同一训练轮次的答题记录整理报告统计和 Review 内容。"""

    total_final_score = 0
    highest_score = 0
    lowest_score = 100
    subjects = []
    round_records = []
    question_details = []

    for record in records:
        final_score = int(record.get("final_score") or 0)
        total_final_score += final_score

        if final_score > highest_score:
            highest_score = final_score
        if final_score < lowest_score:
            lowest_score = final_score

        subject = record.get("subject", "")
        if subject and subject not in subjects:
            subjects.append(subject)

        round_records.append({
            "question_id": record["question_id"],
            "subject": subject,
            "base_score": int(record.get("base_score") or 0),
            "max_score": int(record.get("max_score") or 0),
            "hint_level": int(record.get("hint_level") or 0),
            "hint_deduction": int(record.get("hint_deduction") or 0),
            "final_score": final_score,
            "evaluation_feedback": record.get("evaluation_feedback") or "",
        })

        question_details.append({
            "question_text": record.get("question_text") or "",
            "user_answer": record.get("user_answer") or "",
            "base_score": int(record.get("base_score") or 0),
            "hint_deduction": int(record.get("hint_deduction") or 0),
            "final_score": final_score,
            "evaluation_feedback": record.get("evaluation_feedback") or "",
        })

    completed_count = len(records)
    if completed_count > 0:
        average_score = total_final_score / completed_count
    else:
        average_score = 0

    if not subjects:
        subject_text = "未记录主题"
    else:
        subject_text = "、".join(subjects)

    weak_points = _build_weak_points(records)
    suggestions = _build_improvement_suggestions(weak_points)
    review_result = review_node({
        "subject": subject_text,
        "round_records": round_records,
        "target_count": target_count,
        "round_end_reason": "target_count",
        "reply": "",
    })

    return {
        "subject": subject_text,
        "completed_count": completed_count,
        "target_count": target_count,
        "average_score": round(average_score, 1),
        "highest_score": highest_score,
        "lowest_score": lowest_score,
        "start_time": records[0].get("created_at"),
        "end_time": records[-1].get("created_at"),
        "question_details": question_details,
        "weak_points": weak_points,
        "review_text": review_result["reply"],
        "suggestions": suggestions,
    }


def _build_improvement_suggestions(weak_points: list[dict]) -> list[str]:
    """生成与 Word 内容一致的本轮复习建议。"""

    suggestions = []

    if not weak_points:
        suggestions.append(
            "本轮没有足够的评分点数据形成针对性排序；建议继续完成后续训练，"
            "再结合新增记录判断需要重点复习的内容。"
        )
        return suggestions

    for point in weak_points:
        if len(suggestions) >= 3:
            break

        if point["score_rate"] >= 100:
            continue

        suggestion = (
            f"建议进一步巩固“{point['point']}”（{point['subject']}）。"
            f"本轮得分率为 {point['score_rate']}%，{point['sample_note']}"
        )
        suggestions.append(suggestion)

    if not suggestions:
        suggestions.append(
            "本轮记录中暂未发现低于满分的评分点。建议继续完成后续训练，"
            "积累更多记录后再判断长期薄弱项。"
        )

    return suggestions


def get_round_report_preview(
    owner_email: str,
    thread_id: str,
    round_id: str,
    target_count: int = 10,
) -> dict | None:
    """读取指定完整训练轮次，并整理页面预览所需的报告内容。"""

    records = get_latest_complete_round_records(
        owner_email=owner_email,
        thread_id=thread_id,
        target_count=target_count,
        round_id=round_id,
    )

    if len(records) != target_count:
        return None

    report_data = _build_report_data(records, target_count)
    time_range = (
        f"{_format_time(report_data['start_time'])} 至 "
        f"{_format_time(report_data['end_time'])}"
    )

    return {
        "title": report_data["subject"] + "训练复盘报告",
        "subject": report_data["subject"],
        "completed_count": report_data["completed_count"],
        "target_count": report_data["target_count"],
        "average_score": report_data["average_score"],
        "highest_score": report_data["highest_score"],
        "lowest_score": report_data["lowest_score"],
        "time_range": time_range,
        "question_details": report_data["question_details"],
        "weak_points": report_data["weak_points"],
        "review_text": report_data["review_text"],
        "suggestions": report_data["suggestions"],
    }


def _add_report_sections(document, report_data: dict) -> None:
    """将概览、逐题记录、薄弱点、Review 和建议写入 Word。"""

    document.add_heading("本次训练概览", level=1)
    overview = document.add_table(rows=0, cols=2)
    overview.style = "Table Grid"
    overview_rows = [
        ("主题", report_data["subject"]),
        ("完成题数", f"{report_data['completed_count']}/{report_data['target_count']}"),
        ("平均分", f"{report_data['average_score']}/100"),
        ("最高分", f"{report_data['highest_score']}/100"),
        ("最低分", f"{report_data['lowest_score']}/100"),
        (
            "训练时间",
            f"{_format_time(report_data['start_time'])} 至 "
            f"{_format_time(report_data['end_time'])}",
        ),
    ]
    for label, value in overview_rows:
        cells = overview.add_row().cells
        cells[0].text = label
        cells[1].text = str(value)

    document.add_heading("每道题答题记录", level=1)
    for index, question in enumerate(report_data["question_details"], start=1):
        document.add_heading(f"第 {index} 题", level=2)
        document.add_paragraph("题目：" + str(question["question_text"]))
        document.add_paragraph("你的答案：" + str(question["user_answer"]))
        document.add_paragraph(
            f"AI 评分：基础分 {question['base_score']}/100，"
            f"提示扣分 {question['hint_deduction']}，"
            f"最终分 {question['final_score']}/100"
        )
        document.add_paragraph("AI 反馈：" + str(question["evaluation_feedback"]))

    document.add_heading("知识点掌握情况", level=1)
    weak_points = report_data["weak_points"]
    if weak_points:
        weak_table = document.add_table(rows=1, cols=5)
        weak_table.style = "Table Grid"
        headers = ["主题", "评分点", "作答次数", "得分率", "样本说明"]
        for index, header in enumerate(headers):
            weak_table.rows[0].cells[index].text = header

        for point in weak_points:
            cells = weak_table.add_row().cells
            cells[0].text = str(point["subject"])
            cells[1].text = str(point["point"])
            cells[2].text = str(point["attempt_count"])
            cells[3].text = f"{point['score_rate']}%"
            cells[4].text = str(point["sample_note"])
    else:
        document.add_paragraph("本轮记录没有可用于统计的评分点数据。")

    document.add_heading("整体学习评价", level=1)
    document.add_paragraph(report_data["review_text"])

    document.add_heading("针对性的改进建议", level=1)
    has_actionable_point = False
    for point in weak_points:
        if point["score_rate"] < 100:
            has_actionable_point = True
            break

    if has_actionable_point:
        for suggestion in report_data["suggestions"]:
            document.add_paragraph(suggestion, style="List Bullet")
    else:
        document.add_paragraph(report_data["suggestions"][0])


def generate_round_report(
    owner_email: str,
    thread_id: str,
    target_count: int = 10,
) -> dict | None:
    """查找当前用户当前会话最近一轮完整训练并生成 Word 文件。"""

    records = get_latest_complete_round_records(
        owner_email=owner_email,
        thread_id=thread_id,
        target_count=target_count,
    )
    if not records:
        return None

    round_id = records[0].get("round_id")
    if not round_id:
        return None

    report_data = _build_report_data(records, target_count)
    report_path = get_report_file_path(thread_id, round_id)

    # 本轮报告文件已存在时复用，避免每次发邮件都重复生成。
    if not report_path.is_file():
        from docx import Document

        document = Document()
        document.add_heading(report_data["subject"] + "训练复盘报告", level=0)
        _add_report_sections(document, report_data)

        REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        document.save(report_path)

    report_base_url = f"/reports/{thread_id}/{round_id}"
    report_query = f"?target_count={target_count}"
    return {
        "round_id": round_id,
        "target_count": target_count,
        "title": report_data["subject"] + "训练复盘报告.docx",
        "open_url": report_base_url,
        "preview_url": report_base_url + "/preview" + report_query,
        "download_url": report_base_url + report_query + "&download=true",
    }
