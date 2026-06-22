import asyncio, json, re
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

async def test():
    llm = ChatOllama(
        model='deepseek-r1:14b',
        base_url='http://localhost:11434',
        temperature=0,
        timeout=120,
    )
    response = await llm.ainvoke([
        SystemMessage(content='Respond ONLY with valid JSON: {\"verdict\": \"leak\" or \"safe\", \"confidence\": 0.0-1.0, \"reasoning\": \"one sentence\"}'),
        HumanMessage(content='Is total_rec_prncp (total recovered principal on a loan) data leakage for predicting loan default?'),
    ])
    raw = response.content.strip()
    print('RAW:', repr(raw[:300]))
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    raw = re.sub(r'\`\`\`(?:json)?\s*', '', raw).replace('\`\`\`', '').strip()
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        raw = match.group(0)
    print('EXTRACTED:', repr(raw[:200]))
    parsed = json.loads(raw)
    print('PARSED:', parsed)

asyncio.run(test())