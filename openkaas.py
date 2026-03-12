import asyncio
from openkaas.app import create_engine

async def main():
    # 创建引擎
    engine = create_engine()
    
    # 导入文档
    artifact = await engine.ingest_raw(
        raw_content="""
# 安装准备

步骤1：检查配件清单。
步骤2：确认电源规格。

# 安装流程

步骤3：固定底座。
步骤4：连接控制线缆。
步骤5：上电自检。

# 故障排查

常见问题及解决方案。
        """.strip(),
        file_format="txt",
        business_type="manual",
        kb_id="demo_kb",
        title="设备安装手册",
    )
    print(f"Artifact ID: {artifact.id}")
    print(f"Unit count: {artifact.unit_count}")
    
    # 搜索
    search_result = await engine.tools.search("如何安装设备", kb_id="demo_kb")
    print(f"Found {len(search_result.items)} results:")
    for node in search_result.items:
        print(f"  - [{node.role}] {node.unit_id} (score: {node.score:.4f})")
    
    # 探索子节点
    if search_result.items:
        first = search_result.items[0]
        explore_result = await engine.tools.explore(first.unit_id)
        print(f"Children of '{first.unit_id}':")
        for child in explore_result.children:
            print(f"  - [{child.role}] {child.unit_id}")
    
    # 获取内容
    if search_result.items:
        for node in search_result.items:
            if node.role == "content":
                content_result = await engine.tools.get_content(node.unit_id)
                print(f"Content: {content_result.content[:100]}...")
                break

asyncio.run(main())