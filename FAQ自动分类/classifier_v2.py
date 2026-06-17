"""
客服 FAQ 自动分类脚本 v2
改进版本：优化 Prompt、增加输出验证、错误处理、增量保存
"""
import json
import os
import sys
import time
import logging
from datetime import datetime
from typing import Optional
from openai import OpenAI

# ===================== 配置 =====================

MODEL = "deepseek-v3"
API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MAX_RETRIES = 3  # 最多重试3次
RETRY_DELAY = 2  # 指数退避基数（秒）
SAVE_INTERVAL = 5  # 每处理 N 条增量保存一次

VALID_CATEGORIES = ["退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"]

# ===================== Prompt 模板 =====================

SYSTEM_PROMPT = """你是一个专业的客服问题分类助手。请将用户问题准确分类到以下类别之一。

## 类别定义

| 类别 | 定义 | 典型场景 |
|------|------|----------|
| 退款退货 | 用户要求退款、退货、换货，或咨询退款/退货进度 | "我要退货"、"退款什么时候到"、"怎么换货" |
| 物流查询 | 用户询问包裹位置、配送状态、快递相关 | "快递到哪了"、"包裹显示签收但没收到" |
| 账号问题 | 用户遇到登录、密码、账号安全、绑定等问题 | "密码忘了"、"账号被锁"、"怎么改手机号" |
| 商品咨询 | 用户询问商品信息、规格、库存、价格等 | "有蓝色的吗"、"尺码怎么选"、"能带上飞机吗" |
| 投诉建议 | 用户对服务或商品不满、投诉、提建议 | "服务太差了"、"我要投诉"、"建议加个功能" |
| 其他 | 闲聊、问候、无意义内容、无法归类 | "你好"、"谢谢"、"？？？" |

## 分类规则

1. 以用户的主要诉求为准，而非问题中出现的某些关键词
2. 【关键】如果用户在抱怨退货/退款流程太麻烦，核心诉求是"投诉"，应归为"投诉建议"，而非"退款退货"
3. "退款进度查询"归入"退款退货"
4. 涉及多个意图时，判断哪个是主要诉求
5. 辱骂+具体投诉内容 → "投诉建议"；纯辱骂/无意义 → "其他"
6. 问候、闲聊、纯符号、无实质内容 → "其他"

## 输出格式

必须输出严格的 JSON 对象（不要 markdown 代码块，不要多余文字），格式：
{"category": "类别名称"}"""

USER_PROMPT_TEMPLATE = "请对以下用户问题进行分类：\n\n{question}"

# ===================== 客户端 =====================
#定义OpenAI客户端，用于调用API模型
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),  # 从环境变量获取 API 密钥
    base_url=API_BASE,  # 自定义 API 基础 URL
    timeout=60,  # 60秒超时
    max_retries=2  # 最多重试2次
)

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,  # 记录 INFO 级以上日志
    format="%(asctime)s [%(levelname)s] %(message)s",  # 日志格式
    datefmt="%H:%M:%S"  # 日期格式
)
logger = logging.getLogger(__name__)  # 获取当前模块的日志记录器


# ===================== 核心分类函数 =====================

def classify_question(question: str) -> tuple[str, bool]:
    """
    对单条用户问题进行分类。
    返回: (category, is_valid) 其中 is_valid 表示分类是否在有效列表中。
    如果多次重试后仍无效，返回 ("其他", False)。
    """
    last_error = None  # 最后一次重试时的错误信息

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)}
                ],
                temperature=0,
                seed=42
            )

            raw = response.choices[0].message.content.strip()
            category = _parse_response(raw)

            if category is not None and category in VALID_CATEGORIES:
                return category, True

            if category is not None:
                logger.warning("分类结果不在有效列表中: '%s' (原始响应: %s)，重试 %d/%d",
                               category, raw, attempt + 1, MAX_RETRIES)
            else:
                logger.warning("无法解析响应: '%s'，重试 %d/%d",
                               raw, attempt + 1, MAX_RETRIES)

        except Exception as e:
            last_error = e
            logger.warning("API 调用失败 (尝试 %d/%d): %s", attempt + 1, MAX_RETRIES, e)

        if attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_DELAY * (2 ** attempt))

    logger.error("分类失败，已耗尽重试次数: question='%s', last_error=%s", question, last_error)
    return "其他", False


def _parse_response(raw: str) -> Optional[str]:
    """从模型响应中提取分类名称。支持 JSON 格式和纯文本格式。"""
    raw = raw.strip()

    # 尝试解析 JSON
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            return data.get("category", "").strip()
        except (json.JSONDecodeError, AttributeError):
            pass

    # 尝试从中提取 JSON（如被 markdown 代码块包裹）
    import re
    json_match = re.search(r'\{[^}]*"category"[^}]*\}', raw)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return data.get("category", "").strip()
        except (json.JSONDecodeError, AttributeError):
            pass

    # 兼容旧格式：直接返回纯文本类别
    for cat in VALID_CATEGORIES:
        if cat in raw:
            return cat

    # 如果包含顿号/逗号分隔的多个类别（如 "退款退货、物流查询"），取第一个
    for sep in ["、", ",", "，"]:
        if sep in raw:
            parts = [p.strip() for p in raw.split(sep) if p.strip()]
            valid_parts = [p for p in parts if p in VALID_CATEGORIES]
            if valid_parts:
                return valid_parts[0]

    return None


# ===================== 批量分类 =====================

def batch_classify(input_file: str, output_file: str):
    """批量分类，带增量保存和错误恢复。"""
    # 读取输入
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            questions = json.load(f)
    except FileNotFoundError:
        logger.error("输入文件不存在: %s", input_file)
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("输入文件 JSON 解析失败: %s", e)
        sys.exit(1)

    if not isinstance(questions, list):
        logger.error("输入文件格式错误：应为 JSON 数组")
        sys.exit(1)

    # 验证每个条目
    for i, item in enumerate(questions):
        if not isinstance(item, dict) or 'id' not in item or 'question' not in item:
            logger.warning("第 %d 条数据格式异常，跳过: %s", i + 1, item)

    results = []
    errors = []
    start_time = time.time()

    for idx, item in enumerate(questions):
        question = item.get('question', '').strip()
        if not question:
            logger.warning("第 %d 条问题为空，跳过", item.get('id', idx))
            continue

        logger.info("[%d/%d] 处理中: id=%s question='%s'",
                    idx + 1, len(questions), item.get('id', idx), question[:30])

        category, is_valid = classify_question(question)

        result = {
            'id': item.get('id', idx),
            'question': question,
            'predicted_category': category
        }
        results.append(result)

        if not is_valid:
            errors.append(result)
            logger.warning("  -> 分类结果异常: %s", category)
        else:
            logger.info("  -> %s", category)

        # 增量保存
        if (idx + 1) % SAVE_INTERVAL == 0:
            _save_results(results, output_file)

    # 最终保存
    _save_results(results, output_file)

    # 统计
    elapsed = time.time() - start_time
    success_count = len(results) - len(errors)
    accuracy = success_count / len(results) * 100 if results else 0

    logger.info("=" * 40)
    logger.info("分类完成！")
    logger.info("  总数: %d", len(results))
    logger.info("  成功: %d (%.1f%%)", success_count, accuracy)
    logger.info("  异常: %d", len(errors))
    logger.info("  耗时: %.1f 秒", elapsed)
    logger.info("  结果已保存: %s", output_file)
    logger.info("=" * 40)

    return results


def _save_results(results: list, output_file: str):
    """保存结果到文件。"""
    tmp_file = output_file + ".tmp"
    try:
        with open(tmp_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        os.replace(tmp_file, output_file)
    except Exception as e:
        logger.error("保存结果失败: %s", e)


# ===================== 评估函数 =====================

def evaluate(gold_file: str, pred_file: str):
    """评估分类结果，输出准确率统计。"""
    with open(gold_file, 'r', encoding='utf-8') as f:
        gold = json.load(f)

    with open(pred_file, 'r', encoding='utf-8') as f:
        preds = json.load(f)

    label_map = {item['id']: item['label'] for item in gold}
    pred_map = {item['id']: item['predicted_category'] for item in preds}

    correct = 0
    total = len(label_map)
    detail = []

    for id_, label in sorted(label_map.items()):
        predicted = pred_map.get(id_, "未找到")
        match = "✓" if predicted == label else "✗"
        detail.append({
            'id': id_,
            'question': next((g['question'] for g in gold if g['id'] == id_), ''),
            'label': label,
            'predicted': predicted,
            'match': match == "✓"
        })
        if match == "✓":
            correct += 1

    accuracy = correct / total * 100 if total > 0 else 0

    print(f"\n{'='*50}")
    print(f"  评估报告")
    print(f"{'='*50}")
    print(f"  总样本: {total}")
    print(f"  正确:   {correct}")
    print(f"  错误:   {total - correct}")
    print(f"  准确率: {accuracy:.1f}%")
    print(f"{'='*50}")

    print(f"\n  错误详情:")
    for d in detail:
        if not d['match']:
            print(f"    id {d['id']}: 预测='{d['predicted']}', 正确='{d['label']}'")
            print(f"      问题: {d['question']}")

    return detail, accuracy


# ===================== 命令行入口 =====================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法:")
        print("  python classifier_v2.py classify <输入文件> [输出文件]")
        print("  python classifier_v2.py evaluate <标注文件> <预测结果文件>")
        sys.exit(1)

    command = sys.argv[1]

    if command == "classify":
        input_file = sys.argv[2] if len(sys.argv) > 2 else "test_samples.json"
        output_file = sys.argv[3] if len(sys.argv) > 3 else "new_results.json"
        batch_classify(input_file, output_file)

    elif command == "evaluate":
        if len(sys.argv) < 4:
            print("用法: python classifier_v2.py evaluate <标注文件> <预测结果文件>")
            sys.exit(1)
        evaluate(sys.argv[2], sys.argv[3])

    else:
        print(f"未知命令: {command}")
        sys.exit(1)
