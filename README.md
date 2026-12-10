# SkillLoop AI 智能学习训练与辅导系统

## 一、项目介绍

SkillLoop 是一款基于 LangGraph 与 LangChain 构建的 AI 智能学习训练与辅导系统，面向具有自主学习、知识巩固及技能训练需求的用户。

系统以自然语言交互为入口，通过意图识别、状态管理与多节点任务编排，将智能出题、答题评分、分级提示、知识答疑、学习复盘及学习报告等功能整合到统一的对话场景中，形成从知识学习到训练反馈的学习闭环。

## 二、核心功能与亮点

- **智能意图识别**：识别用户的训练、答题、提示、知识答疑及进度查询等意图，实现不同业务场景的动态路由。
- **学习训练闭环**：支持智能出题、答案评估、分级提示、训练复盘及学习进度分析。
- **独立 Tutor 辅导**：通过 Tutor 子 Agent 实现知识讲解与多轮答疑，结合上下文提供学习辅导。
- **状态与记忆管理**：结合 PracticeState、SQLite Checkpointer、Redis 与摘要中间件，实现训练状态保存和对话上下文管理。
- **学习数据与报告**：支持学习数据统计、可视化展示、Word 学习报告生成及邮件发送。
- **异常降级设计**：设计请求超时检测与本地模型备用机制，提高系统的可用性。

## 三、核心技术栈

| 技术模块       | 技术选型                |
| -------------- | ----------------------- |
| 开发语言       | Python                  |
| Agent 编排     | LangGraph               |
| 大模型应用框架 | LangChain               |
| 后端服务       | FastAPI                 |
| 大语言模型     | Qwen、Ollama            |
| 业务数据存储   | MySQL                   |
| 状态持久化     | SQLite Checkpointer     |
| 缓存与近期记忆 | Redis                   |
| 上下文管理     | SummarizationMiddleware |
| 用户身份认证   | JWT                     |
| 前端交互       | Vue 3、Fetch            |
| 数据可视化     | ECharts                 |
| 报告生成与发送 | python-docx、SMTP       |

## 四、系统整体架构

系统采用分层架构设计，将前端交互、后端服务、Agent 业务编排、模型调用及数据存储进行职责划分。

通过主 LangGraph 负责业务流程调度，Tutor 子 Agent 负责独立知识辅导，并结合多层记忆机制实现对话上下文管理。

```mermaid
flowchart TD
    subgraph Frontend["① 前端与接入层"]
        User(["用户提问 / 操作"])
        Timeout["AbortController<br/>30秒超时检测"]:::todo
        Fallback["Ollama 本地备用聊天接口"]:::todo
        User --> Timeout
        Timeout -.->|超时未响应| Fallback
    end

    subgraph FastAPI["② FastAPI 服务层"]
        LogMiddleware["HTTP 请求日志中间件<br/>路径 / 状态码 / 耗时"]:::done
        MainRouter["主业务路由"]
        Timeout -->|正常请求| LogMiddleware
        LogMiddleware --> MainRouter
    end

    subgraph LangGraph["③ 主 LangGraph 业务流"]
        Intent["Intent 意图识别"]
        Manager["Manager 路由分发"]
        MainRouter --> Intent --> Manager
        Manager -->|知识答疑| TutorNode["Tutor 节点"]
        Manager -->|其他业务| OtherNodes["出题 / 评分 / 复盘等节点"]
    end

    subgraph TutorAgent["④ Tutor 子 Agent - LangChain"]
        Summarization["SummarizationMiddleware<br/>消息达到8条触发摘要"]:::done
        Qwen["通义千问大模型"]
        TutorNode --> Summarization --> Qwen
    end

    subgraph Storage["⑤ 存储与记忆体系"]
        LogDB[("日志文件 / 控制台")]:::done
        SQLite[("SQLite Checkpointer<br/>主图状态 / 子Agent状态")]:::memory
        Redis[("Redis 近期记忆<br/>20条近期消息")]:::memory
        MySQL[("MySQL 用户长期记忆")]:::todo

        LogMiddleware -.->|打印| LogDB
        TutorNode <-->|读写上下文| Redis
        Summarization <-->|保存摘要State| SQLite
        OtherNodes <-->|答题进度| SQLite
        TutorAgent -.->|未来读取用户画像| MySQL
    end

    ID_Info["核心 ID 规范<br/>owner_email：用户归属<br/>thread_id：会话<br/>round_id：轮次<br/>summary_thread_id：子Agent摘要"]
    MySQL --- ID_Info

    classDef done fill:#d4edda,stroke:#28a745,color:#155724
    classDef todo fill:#fff3cd,stroke:#ffc107,stroke-dasharray:5 5,color:#856404
    classDef memory fill:#cce5ff,stroke:#004085,color:#004085
```

图例说明：

- 绿色：已实现的功能模块
- 蓝色：状态与记忆存储模块
- 黄色虚线：原架构设计中的待完善模块

## 五、LangGraph 核心业务流程

系统通过 PracticeState 维护训练过程中的共享状态，由 Intent 节点识别用户意图及相关槽位，Manager 节点结合当前意图与训练阶段进行条件路由，将任务分发至不同业务节点。

各业务节点分别负责出题、提示、评分、答疑、进度分析及训练复盘，实现业务逻辑解耦与多轮学习交互。

````mermaid
```mermaid
graph TD
    A["START"] --> B["Intent：识别意图和槽位"]
    B --> C["Manager：读取 intent 和 phase"]

    C -->|"开始训练或下一题"| D["Question：查题并更新状态"]
    D --> E{"Question 路由"}
    E -->|"取到题目"| F["等待用户回答"]
    E -->|"题库耗尽"| G["Review：汇总本轮"]
    G --> H["本轮训练结束"]

    C -->|"请求提示"| I["Hint：逐级提示"]
    I --> J["等待后续消息"]

    C -->|"提交答案"| K["Evaluate：评分并保存"]
    K --> L{"训练轮次路由"}

    L -->|"达到目标题数"| M["等待用户明确继续"]
    L -->|"有效评分但未到目标"| G
    L -->|"评分或保存失败"| N["保留当前题目"]

    C -->|"知识答疑"| O["Tutor：知识讲解"]
    O --> P["答疑完成"]

    C -->|"进度分析"| Q["Progress：统计并解读"]
    Q --> R["进度查询完成"]

    C -->|"普通闲聊"| S["Manager 调用 Ollama"]
    S --> T["闲聊回复完成"]

    C -->|"报告或邮件及其他任务"| U["API 后处理或返回"]

    classDef core fill:#e0edff,stroke:#3974c6,color:#173b70;
    classDef business fill:#e5f4e8,stroke:#48945a,color:#24552e;
    classDef finish fill:#f3f4f6,stroke:#9ca3af,color:#374151;

    class B,C core;
    class D,G,I,K,O,Q,S business;
    class F,H,J,M,N,P,R,T,U finish;
```
````

### 核心节点职责

| 节点     | 主要职责                       |
| -------- | ------------------------------ |
| Intent   | 用户意图识别与槽位提取         |
| Manager  | 根据意图和当前状态进行任务分发 |
| Question | 题目查询与训练状态更新         |
| Hint     | 根据训练情况提供分级提示       |
| Evaluate | 答案评估、评分及记录保存       |
| Tutor    | 独立知识答疑与学习辅导         |
| Progress | 学习数据统计与进度分析         |
| Review   | 训练复盘与学习情况总结         |
