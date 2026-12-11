"""Thin wrapper around any OpenAI-compatible chat API (OpenAI, DeepSeek, Qwen, etc.).

Every AI feature in the app has a rule-based fallback, so the app still runs
without an API key. When a key is configured, the LLM is used for:
  * turning policy text into JSON rules
  * generating extra hypothetical stress-test scenarios
  * writing the narrative of the policy assessment report
"""  # 模块说明文档到此结束：本文件是调用大模型的统一接口
from __future__ import annotations  # 让类型注解延迟解析，兼容较老的 Python 版本

import json  # json：把大模型返回的文字解析成 Python 数据
import re  # re：正则表达式，用来在文字里查找模式
from dataclasses import dataclass  # dataclass：自动生成 __init__ 等方法的类装饰器
from typing import Optional  # Optional[X] 表示“X 或 None”


@dataclass  # @dataclass：下面这个类只用来存放数据
class LLMConfig:  # 大模型配置：key、接口地址、模型名
    api_key: str = ""  # API 密钥，默认为空字符串（即不使用 AI）
    base_url: str = ""  # 接口地址，留空则使用 OpenAI 官方地址
    model: str = "gpt-4o-mini"  # 模型名，默认 gpt-4o-mini

    @property  # @property：让 enabled 像属性一样读取，不用加括号
    def enabled(self) -> bool:  # 判断是否启用 AI 功能
        return bool(self.api_key.strip())  # 只要填了 key（去掉空格后不为空）就算启用


def chat(cfg: LLMConfig, system: str, user: str, temperature: float = 0.2) -> str:  # 发送一次对话请求，返回模型的回答文字
    from openai import OpenAI  # 在函数里导入 openai，没用 AI 时就不需要加载这个库

    client = OpenAI(api_key=cfg.api_key.strip(), base_url=cfg.base_url.strip() or None)  # 创建客户端：填入 key 和接口地址（空字符串转成 None 表示用默认地址）
    resp = client.chat.completions.create(  # 调用“对话补全”接口
        model=cfg.model.strip() or "gpt-4o-mini",  # 指定模型，没填则用 gpt-4o-mini
        temperature=temperature,  # temperature 越低回答越稳定，越高越有创意
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],  # 消息列表：system 是给模型的角色设定，user 是用户的问题
    )  # 请求参数结束
    return resp.choices[0].message.content or ""  # 取第一个回答的文字内容，为空时返回空字符串


def extract_json(text: str) -> Optional[object]:  # 从大模型的回复里提取 JSON 数据
    """Pull the first JSON object/array out of an LLM reply (handles ```json fences)."""  # 函数说明：能处理 ```json 代码块包裹的情况
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)  # 先找有没有 ```json ... ``` 代码块（re.S 让 . 能匹配换行）
    if fence:  # 如果找到了代码块
        text = fence.group(1)  # 只保留代码块里面的内容
    for opener, closer in (("{", "}"), ("[", "]")):  # 依次尝试找 {...} 对象和 [...] 数组
        start, end = text.find(opener), text.rfind(closer)  # 找第一个左括号和最后一个右括号的位置
        if start != -1 and end > start:  # 两个括号都找到，并且顺序正确
            try:  # 尝试解析
                return json.loads(text[start : end + 1])  # 把括号之间的文字解析成 JSON 并返回
            except json.JSONDecodeError:  # 解析失败（格式不对）
                continue  # 继续尝试下一种括号
    return None  # 都失败则返回 None，调用方会改用规则法
