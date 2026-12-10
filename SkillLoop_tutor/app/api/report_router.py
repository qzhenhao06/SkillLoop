"""经过登录身份验证的 Word 训练报告下载接口。"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.auth_router import get_current_email
from app.db.chat_history import get_conversation
from app.db.practice_record import get_latest_complete_round_records
from app.services.word_report import get_report_file_path, get_round_report_preview


report_router = APIRouter()


@report_router.get("/reports/{thread_id}/{round_id}/preview")
def preview_report(
    thread_id: str,
    round_id: str,
    target_count: int = Query(default=10, ge=1, le=30),
    owner_email: str = Depends(get_current_email),
) -> dict:
    """验证会话归属后，返回当前用户指定训练轮次的报告预览数据。"""

    try:
        thread_id = str(UUID(thread_id))
        round_id = str(UUID(round_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail="报告不存在。") from error

    conversation = get_conversation(owner_email, thread_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="报告不存在。")

    try:
        report_path = get_report_file_path(thread_id, round_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail="报告不存在。") from error

    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="报告不存在。")

    try:
        preview_data = get_round_report_preview(
            owner_email=owner_email,
            thread_id=thread_id,
            round_id=round_id,
            target_count=target_count,
        )
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="报告预览暂不可用，请稍后重试。",
        ) from error

    if preview_data is None:
        raise HTTPException(status_code=404, detail="报告不存在。")

    return preview_data


@report_router.get("/reports/{thread_id}/{round_id}")
def open_or_download_report(
    thread_id: str,
    round_id: str,
    download: bool = False,
    target_count: int = Query(default=10, ge=1, le=30),
    owner_email: str = Depends(get_current_email),
) -> FileResponse:
    """验证会话归属和完整训练记录后，才返回报告文件。"""

    try:
        thread_id = str(UUID(thread_id))
        round_id = str(UUID(round_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail="报告不存在。") from error

    conversation = get_conversation(owner_email, thread_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="报告不存在。")

    try:
        records = get_latest_complete_round_records(
            owner_email=owner_email,
            thread_id=thread_id,
            target_count=target_count,
            round_id=round_id,
        )
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="报告服务暂不可用，请检查题库迁移是否已执行。",
        ) from error

    if len(records) != target_count:
        raise HTTPException(status_code=404, detail="报告不存在。")

    try:
        report_path = get_report_file_path(thread_id, round_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail="报告不存在。") from error

    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="报告文件不存在，请重新生成。")

    response_type = "attachment" if download else "inline"
    return FileResponse(
        report_path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename="SkillLoop_Training_Report.docx",
        content_disposition_type=response_type,
    )
