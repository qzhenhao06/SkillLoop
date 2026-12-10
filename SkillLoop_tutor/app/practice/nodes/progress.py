"""统计近期学习数据，并生成自然语言学习报告。"""

import json
from datetime import datetime, timedelta

from app.db.practice_record import get_recent_progress_records
from app.prompts.prompt_loader import load_prompt
from app.practice.nodes.intent import create_qwen_model
from app.practice.state.practice_state import PracticeState


PROGRESS_PROMPT_DATA = load_prompt("progress.yaml")
PROGRESS_RULES = "\n".join(PROGRESS_PROMPT_DATA["rule"])
PROGRESS_PROMPT = f"""【角色】
{PROGRESS_PROMPT_DATA["role"]}

【任务】
{PROGRESS_PROMPT_DATA["task"]}

【规则】
{PROGRESS_RULES}

【输出要求】
{PROGRESS_PROMPT_DATA["output"]}
"""

MIN_WEAKNESS_SAMPLE_COUNT = 3
MAX_WEAK_POINTS = 5


def _get_current_time() -> datetime:
    """获取本次进度查询使用的当前时间。"""

    return datetime.now()


def _read_json_list(value: str) -> list:
    """解析 MySQL JSON 字段；PyMySQL 返回的是 JSON 字符串。"""

    try:
        parsed_value = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []

    if isinstance(parsed_value, list):
        return parsed_value

    return []


def _prepare_progress_request(days, subject_filter):
    """统一整理查询天数、主题和时间范围。"""

    if type(days) is not int or days < 1:
        days = 7

    if not isinstance(subject_filter, str):
        subject_filter = ""

    subject_filter = subject_filter.strip()
    end_time = _get_current_time()

    return days, subject_filter, end_time


def _get_progress_records(
    days,
    subject_filter,
    end_time,
    owner_email: str | None = None,
) -> list[dict]:
    """读取近期答题记录，并按主题筛选。"""

    query_arguments = {
        "days": days,
        "end_time": end_time,
    }
    if owner_email:
        query_arguments["owner_email"] = owner_email

    records = get_recent_progress_records(**query_arguments)

    if not subject_filter:
        return records

    filtered_records = []

    for record in records:
        record_subject = record["subject"]

        if record_subject.lower() == subject_filter.lower():
            filtered_records.append(record)

    return filtered_records


def _build_weak_points(records: list[dict]) -> list[dict]:
    """只根据评分点结果计算薄弱点，不计算总览和每日趋势。"""

    point_totals = {}

    for record in records:
        subject_name = record["subject"]
        rubric = _read_json_list(record.get("rubric_json"))
        rubric_max_scores = {}

        for rubric_item in rubric:
            if not isinstance(rubric_item, dict):
                continue

            point_key = rubric_item.get("key")
            point_max_score = rubric_item.get("max_score")

            if isinstance(point_key, str) and isinstance(point_max_score, (int, float)):
                rubric_max_scores[point_key] = float(point_max_score)

        evaluation_items = _read_json_list(record.get("evaluation_items"))

        for evaluation_item in evaluation_items:
            if not isinstance(evaluation_item, dict):
                continue

            point_key = evaluation_item.get("key")
            point_score = evaluation_item.get("score")

            # 评分点必须能在题目 Rubric 中找到满分，才参与得分率统计。
            if point_key not in rubric_max_scores:
                continue
            if not isinstance(point_score, (int, float)):
                continue

            if subject_name not in point_totals:
                point_totals[subject_name] = {}

            if point_key not in point_totals[subject_name]:
                point_totals[subject_name][point_key] = {
                    "attempt_count": 0,
                    "total_score": 0,
                    "total_max_score": 0,
                }

            point_data = point_totals[subject_name][point_key]
            point_data["attempt_count"] += 1
            point_data["total_score"] += float(point_score)
            point_data["total_max_score"] += rubric_max_scores[point_key]

    weak_point_candidates = []

    for subject_name in point_totals:
        subject_points = point_totals[subject_name]

        for point_key in subject_points:
            point_data = subject_points[point_key]
            total_score = point_data["total_score"]
            total_max_score = point_data["total_max_score"]

            if total_max_score > 0:
                score_rate = total_score * 100 / total_max_score
            else:
                score_rate = 0

            sample_count = point_data["attempt_count"]

            if sample_count < MIN_WEAKNESS_SAMPLE_COUNT:
                sample_note = (
                    f"样本只有 {sample_count} 次，仅作初步观察，不能据此下确定结论。"
                )
            else:
                sample_note = f"基于 {sample_count} 次作答，可作为相对薄弱点参考。"

            weak_point_candidates.append({
                "subject": subject_name,
                "point": point_key,
                "attempt_count": sample_count,
                "total_score": round(total_score, 1),
                "total_max_score": round(total_max_score, 1),
                "score_rate": round(score_rate, 1),
                "sample_note": sample_note,
            })

    weak_point_candidates.sort(key=lambda item: item["score_rate"])
    weak_points = []

    for index in range(len(weak_point_candidates)):
        if index >= MAX_WEAK_POINTS:
            break
        weak_points.append(weak_point_candidates[index])

    return weak_points


def _build_progress_data(
    records: list[dict],
    days: int,
    end_time: datetime,
) -> dict:
    """汇总整体、主题、每日趋势和薄弱点评分数据。"""

    start_time = end_time - timedelta(days=days)

    # 先为查询范围内的每个日期建一行，没有答题的日期也保留。
    daily_by_date = {}
    current_date = start_time.date()

    while current_date <= end_time.date():
        date_text = current_date.isoformat()
        daily_by_date[date_text] = {
            "date": date_text,
            "attempt_count": 0,
            "total_final_score": 0,
            "total_max_score": 0,
        }
        current_date += timedelta(days=1)

    subject_totals = {}
    completed_attempts = 0
    total_final_score = 0
    total_max_score = 0

    for record in records:
        subject_name = record["subject"]
        final_score = float(record.get("final_score") or 0)
        record_max_score = float(record.get("max_score") or 0)
        date_text = record["created_at"].date().isoformat()

        completed_attempts += 1
        total_final_score += final_score
        total_max_score += record_max_score

        if subject_name not in subject_totals:
            subject_totals[subject_name] = {
                "attempt_count": 0,
                "total_final_score": 0,
                "total_max_score": 0,
            }

        subject_totals[subject_name]["attempt_count"] += 1
        subject_totals[subject_name]["total_final_score"] += final_score
        subject_totals[subject_name]["total_max_score"] += record_max_score

        if date_text in daily_by_date:
            daily_by_date[date_text]["attempt_count"] += 1
            daily_by_date[date_text]["total_final_score"] += final_score
            daily_by_date[date_text]["total_max_score"] += record_max_score

    if completed_attempts > 0:
        average_final_score = total_final_score / completed_attempts
    else:
        average_final_score = 0

    if total_max_score > 0:
        overall_score_rate = total_final_score * 100 / total_max_score
    else:
        overall_score_rate = 0

    summary = {
        "completed_attempts": completed_attempts,
        "total_final_score": round(total_final_score, 1),
        "total_max_score": round(total_max_score, 1),
        "average_final_score": round(average_final_score, 1),
        "score_rate": round(overall_score_rate, 1),
    }

    subject_stats = []

    for subject_name in subject_totals:
        subject_total = subject_totals[subject_name]
        subject_attempts = subject_total["attempt_count"]
        subject_score = subject_total["total_final_score"]
        subject_max = subject_total["total_max_score"]

        if subject_attempts > 0:
            subject_average = subject_score / subject_attempts
        else:
            subject_average = 0

        if subject_max > 0:
            subject_rate = subject_score * 100 / subject_max
        else:
            subject_rate = 0

        subject_stats.append({
            "subject": subject_name,
            "attempt_count": subject_attempts,
            "total_final_score": round(subject_score, 1),
            "total_max_score": round(subject_max, 1),
            "average_final_score": round(subject_average, 1),
            "score_rate": round(subject_rate, 1),
        })

    daily_trend = []

    for date_text in daily_by_date:
        daily_stat = daily_by_date[date_text]
        daily_attempts = daily_stat["attempt_count"]
        daily_score = daily_stat["total_final_score"]
        daily_max = daily_stat["total_max_score"]

        if daily_attempts > 0:
            daily_average = round(daily_score / daily_attempts, 1)
            daily_rate = round(daily_score * 100 / daily_max, 1)
        else:
            # 无作答日用 None 表示没有数据，避免图表把它当作零分。
            daily_average = None
            daily_rate = None

        daily_trend.append({
            "date": date_text,
            "attempt_count": daily_attempts,
            "total_final_score": round(daily_score, 1),
            "average_final_score": daily_average,
            "score_rate": daily_rate,
        })

    weak_points = _build_weak_points(records)

    return {
        "time_range": {
            "days": days,
            "window_type": "rolling_24_hours",
            "start": start_time.isoformat(),
            "end": end_time.isoformat(),
            "start_date": start_time.date().isoformat(),
            "end_date": end_time.date().isoformat(),
        },
        "summary": summary,
        "subject_stats": subject_stats,
        "daily_trend": daily_trend,
        "weak_points": weak_points,
        "data_notes": [
            "评分点满分来自当前题库 rubric_json；若题目 rubric 后来被修改，历史评分点得分率可能与当时设置不同。",
            "样本少于 3 次的评分点只作为初步观察，不作为确定的薄弱结论。",
        ],
    }


def get_recent_weak_points(
    subject_filter: str = "",
    days: int = 7,
) -> list[dict]:
    """查询近期可靠弱点所需的评分点统计，不调用大模型。"""

    days, subject_filter, end_time = _prepare_progress_request(
        days,
        subject_filter,
    )
    records = _get_progress_records(days, subject_filter, end_time)

    return _build_weak_points(records)


def _build_fallback_report(progress_data: dict) -> str:
    """Qwen 不可用时，根据 Python 统计结果生成简短报告。"""

    summary = progress_data["summary"]
    time_range = progress_data["time_range"]
    completed_attempts = summary["completed_attempts"]

    if completed_attempts == 0:
        return "所选时间范围内没有查到作答记录。"

    reply = (
        f"最近 {time_range['days']} 天完成作答 {completed_attempts} 次，"
        f"平均最终分 {summary['average_final_score']}/100，"
        f"得分率 {summary['score_rate']}%。"
    )

    if progress_data["weak_points"]:
        weak_point = progress_data["weak_points"][0]
        reply += (
            f"相对较低的评分点是“{weak_point['point']}”（{weak_point['subject']}），"
            f"得分率 {weak_point['score_rate']}%，{weak_point['sample_note']}"
        )

    return reply


def _get_progress_data(
    days,
    subject_filter,
    end_time,
    owner_email: str,
) -> tuple[dict, bool]:
    """查询答题记录并生成统计数据；第二个返回值表示数据库是否查询失败。"""

    if not owner_email:
        progress_data = _build_progress_data([], days, end_time)
        return progress_data, True

    try:
        records = _get_progress_records(
            days,
            subject_filter,
            end_time,
            owner_email=owner_email,
        )
    except Exception:
        progress_data = _build_progress_data([], days, end_time)
        query_failed = True
        return progress_data, query_failed

    progress_data = _build_progress_data(records, days, end_time)
    query_failed = False
    return progress_data, query_failed


def _build_progress_report(
    progress_data,
    subject_filter,
    query_failed,
) -> str:
    """根据统计结果生成无记录提示、Qwen 报告或兜底报告。"""

    if query_failed:
        return "近期学习记录查询失败，训练状态没有变化，请稍后重试。"

    summary = progress_data["summary"]
    completed_attempts = summary["completed_attempts"]
    days = progress_data["time_range"]["days"]

    if completed_attempts == 0:
        if subject_filter:
            return f"最近 {days} 天没有查到“{subject_filter}”的作答记录。"
        return f"最近 {days} 天没有查到作答记录。"

    human_message = (
        "以下结构化统计由 Python 根据 MySQL 真实记录计算。"
        "请只解读数据、说明样本限制并给出建议，不要重新计算或补造数据：\n"
    )
    human_message += json.dumps(progress_data, ensure_ascii=False)

    try:
        model = create_qwen_model(temperature=0.3)
        response = model.invoke(
            [
                ("system", PROGRESS_PROMPT),
                ("human", human_message),
            ]
        )
        report = response.content.strip()
    except Exception:
        report = ""

    if not report:
        report = _build_fallback_report(progress_data)

    return report


def progress_node(state: PracticeState) -> dict:
    """调度近期学习查询，并只返回回复和结构化统计数据。"""

    # 从 State 中读取用户选择的查询天数和主题。
    slots = state.get("slots", {})
    requested_days = slots.get("days", 7)
    requested_subject = slots.get("subject", "")
    owner_email = state.get("owner_email", "")

    # 统一检查参数并确定本次查询的时间范围。
    days, subject_filter, end_time = _prepare_progress_request(
        requested_days,
        requested_subject,
    )

    # 查询记录并计算 Python 统计结果。
    progress_data, query_failed = _get_progress_data(
        days,
        subject_filter,
        end_time,
        owner_email,
    )

    # 根据统计结果生成自然语言报告或相应的兜底提示。
    report = _build_progress_report(
        progress_data,
        subject_filter,
        query_failed,
    )

    return {
        "reply": report,
        "progress_data": progress_data,
        "progress_query_failed": query_failed,
    }
