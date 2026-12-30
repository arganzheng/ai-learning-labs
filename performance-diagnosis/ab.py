# https://arganzheng.life/slow-inference-from-ttft-and-tpot-to-root-cause.html
import asyncio, sys
from openai import AsyncOpenAI
client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
MODEL = sys.argv[2]

def schema(tag, n=120):                       # 字段名带上 tag，缓存就不会命中
    return {"type": "object", "additionalProperties": False,
            "properties": {f"f_{tag}_{i}": {"type": "string", "maxLength": 40} for i in range(n)},
            "required": [f"f_{tag}_{i}" for i in range(n)]}

async def one(i, same):
    s = schema("same" if same else f"{sys.argv[3]}_{i}")
    await client.chat.completions.create(
        model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "生成一条示例数据"}],
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": s}})

async def main():
    same = sys.argv[1] == "same"
    await asyncio.gather(*(one(i, same) for i in range(16)))
asyncio.run(main())
# python ab.py same <模型> r1；等指标平稳后再 python ab.py diff <模型> r1；第二轮把 r1 换成 r2
